"""Orchestrate inference, services, and persistence for M5 workflows."""

import logging
from pathlib import Path
from shutil import rmtree
from uuid import UUID, uuid4

from fastapi import UploadFile
from sqlalchemy.orm import Session

from inspectai_backend import repositories
from inspectai_backend.config import Settings
from inspectai_backend.contracts import (
    InspectionFile,
    ModelInfo,
    ReportRequest,
    ReviewMode,
    VisualReview,
)
from inspectai_backend.database import Document, Inspection, Report
from inspectai_backend.runtime import RagRuntime, VisionRuntime, available
from inspectai_backend.uploads import (
    IMAGE_TYPES,
    PDF_TYPE,
    ApiError,
    save_upload,
    validate_image,
)
from inspectai_rag.contracts import GroundedAnswer, InspectionContext, SourceKind

logger = logging.getLogger(__name__)
DEPENDENCY_ERRORS = (ImportError, KeyError, OSError, RuntimeError, ValueError)


def inspection(db: Session, inspection_id: UUID) -> Inspection:
    """Look up a persisted inspection or raise a public 404."""
    row = db.get(Inspection, inspection_id)
    if row is None:
        raise ApiError(404, "inspection_not_found", "Inspection not found.")
    return row


def observation(row: Inspection) -> str:
    """Describe the saved measurements without a diagnosis."""
    return (
        f"Inspection classified as {row.classification}. "
        f"Image anomaly score {row.anomaly_score:.6g} "
        f"at a threshold of {row.image_threshold:.6g}. "
        f"{row.above_threshold_pixels:,} of {row.width * row.height:,} pixels "
        f"exceeded the pixel threshold of {row.pixel_threshold:.6g}."
    )


class Workflows:
    """Manage local inspection and document data across API requests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = settings.upload_dir.resolve()
        self.max_bytes = settings.max_upload_size_mb * 1024**2
        self.vision = VisionRuntime(settings)
        self.rag = RagRuntime(settings)

    def models(self) -> list[ModelInfo]:
        """Return all active models after verifying their artifacts."""
        with available(self.vision.lock, "Inspection model"):
            try:
                return self.vision.models()
            except DEPENDENCY_ERRORS as error:
                raise self._unavailable("model") from error

    def visual_review(self, upload: UploadFile, mode: ReviewMode) -> VisualReview:
        """Keep experimental screening out of inspection history and analytics."""
        with available(self.vision.lock, "Inspection model"):
            directory = self._new_directory("reviews", uuid4())
            try:
                path, _ = save_upload(upload, directory, self.max_bytes, IMAGE_TYPES)
                validate_image(path, self.settings.max_image_pixels)
                return self._review_validated(path, mode)
            finally:
                rmtree(directory)

    def _review_validated(self, path: Path, mode: ReviewMode) -> VisualReview:
        try:
            return self.vision.visual_review(path, mode)
        except DEPENDENCY_ERRORS as error:
            raise self._unavailable("screening") from error

    def inspect(
        self, db: Session, upload: UploadFile, *, automatic: bool = False
    ) -> Inspection | VisualReview:
        """Save matched inspections and optionally review unmatched photos in memory."""
        with available(self.vision.lock, "Inspection model"):
            inspection_id = uuid4()
            directory = self._new_directory("inspections", inspection_id)
            retain_files = False
            try:
                path, digest = save_upload(
                    upload, directory, self.max_bytes, IMAGE_TYPES
                )
                validate_image(path, self.settings.max_image_pixels)
                output = directory / "prediction"
                if automatic and self.settings.ml_board_models_dir is None:
                    # A single unregistered model cannot establish the board identity.
                    return self._review_validated(path, "ensemble")
                try:
                    models = {m.id: m for m in self.vision.models()}
                    result = self.vision.predict(path, output)
                    model = models[result["model_id"]]
                except ApiError as error:
                    if automatic and error.detail["code"] == "unsupported_board":
                        return self._review_validated(path, "ensemble")
                    raise
                except DEPENDENCY_ERRORS as error:
                    raise self._unavailable("model") from error
                repositories.register_model(db, model)
                row = Inspection(
                    id=inspection_id,
                    board_category=model.board_category,
                    image_name=path.name,
                    image_path=self._relative(path),
                    artifact_path=self._relative(output),
                    input_sha256=digest,
                    **{
                        key: result[key]
                        for key in (
                            "model_id",
                            "classification",
                            "anomaly_score",
                            "image_threshold",
                            "pixel_threshold",
                            "score_semantics",
                            "latency_ms",
                            "width",
                            "height",
                            "above_threshold_pixels",
                        )
                    },
                )
                db.add(row)
                db.flush()
                # A lost commit acknowledgement may still leave a committed row.
                retain_files = True
                db.commit()
                return row
            finally:
                if not retain_files:
                    rmtree(directory, ignore_errors=True)

    def upload_document(
        self, db: Session, upload: UploadFile, provenance: str, source_kind: SourceKind
    ) -> tuple[Document, bool]:
        """Publish metadata only after the PDF is validated and indexed."""
        with available(self.rag.lock, "Document index"):
            directory = self._new_directory("documents", uuid4())
            retain_files = False
            try:
                path, digest = save_upload(upload, directory, self.max_bytes, PDF_TYPE)
                previous = db.get(Document, digest)
                if previous is not None:
                    if previous.deleted_at is not None:
                        raise ApiError(
                            409,
                            "deletion_pending",
                            "Retry deletion before re-uploading.",
                        )
                    return previous, False
                try:
                    with self.rag.index() as index:
                        try:
                            indexed = index.ingest(
                                path, provenance, source_kind, replace_metadata=True
                            )
                        except ValueError as error:
                            raise ApiError(
                                422,
                                "invalid_pdf",
                                "Upload an unencrypted text PDF within the limits.",
                            ) from error
                except DEPENDENCY_ERRORS as error:
                    raise self._unavailable("document_index") from error
                row = Document(
                    id=digest,
                    name=path.name,
                    path=self._relative(path),
                    provenance=provenance,
                    source_kind=source_kind,
                    chunk_count=indexed["chunks"],
                )
                db.add(row)
                db.flush()
                retain_files = True
                db.commit()
                return row, True
            finally:
                if not retain_files:
                    rmtree(directory, ignore_errors=True)

    def delete_document(self, db: Session, document_id: str) -> None:
        """Hide first and retry cleanup if either local storage operation fails."""
        with available(self.rag.lock, "Document index"):
            row = db.get(Document, document_id)
            if row is None:
                raise ApiError(404, "document_not_found", "Document not found.")
            repositories.mark_deleted(db, row)
            path = self._stored_path(row.path, "documents")
            try:
                with self.rag.index() as index:
                    index.delete(document_id)
                path.unlink(missing_ok=True)
                if path.parent.exists():
                    path.parent.rmdir()
            except DEPENDENCY_ERRORS as error:
                raise self._unavailable("document_index") from error
            db.delete(row)
            db.commit()

    def chat(
        self,
        db: Session,
        question: str,
        source_kind: SourceKind,
        row: Inspection | None = None,
        requested_ids: list[str] | None = None,
    ) -> GroundedAnswer:
        """Scope answers to visible indexed documents and persisted observations."""
        context = InspectionContext(observations=[observation(row)] if row else [])
        with available(self.rag.lock, "Copilot"):
            paths = repositories.active_document_paths(db, source_kind, requested_ids)
            if requested_ids is not None and set(paths) != set(requested_ids):
                raise ApiError(
                    404, "document_not_found", "A requested document is unavailable."
                )
            db.rollback()
            try:
                return self.rag.answer(
                    question,
                    context,
                    tuple(paths),
                    source_kind,
                    path_for=lambda document_id: self._stored_path(
                        paths[document_id], "documents"
                    ),
                )
            except DEPENDENCY_ERRORS as error:
                raise self._unavailable("copilot") from error

    def report(self, db: Session, row: Inspection, request: ReportRequest) -> Report:
        """Persist an inspection report even if optional evidence is unavailable."""
        report = Report(
            id=uuid4(),
            inspection_id=row.id,
            observation=observation(row),
            question=request.question,
            evidence_status="inspection_only",
            citations=[],
        )
        if request.question is not None:
            try:
                answer = self.chat(db, request.question, request.source_kind, row)
            except ApiError as error:
                if error.status_code != 503:
                    raise
                report.evidence_status = "unavailable"
            else:
                report.evidence_status = "abstained" if answer.abstained else "grounded"
                report.answer = answer.answer
                report.citations = [
                    citation.model_dump(mode="json") for citation in answer.citations
                ]
        db.add(report)
        db.flush()
        db.commit()
        return report

    def inspection_file(self, row: Inspection, kind: InspectionFile) -> Path:
        """Resolve a managed image path without accepting a client filename."""
        relative = (
            row.image_path if kind == "image" else f"{row.artifact_path}/{kind}.png"
        )
        path = self._stored_path(relative, "inspections")
        if not path.is_file():
            raise ApiError(
                404, "artifact_not_found", "Inspection image is unavailable."
            )
        return path

    def _new_directory(self, bucket: str, identifier: UUID) -> Path:
        directory = self._stored_path(f"{bucket}/{identifier}", bucket)
        directory.mkdir(parents=True, exist_ok=False)
        return directory

    def _stored_path(self, relative: str, bucket: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root / bucket) or path == self.root / bucket:
            raise ApiError(
                500, "invalid_storage_path", "Invalid application storage path."
            )
        return path

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    @staticmethod
    def _unavailable(component: str) -> ApiError:
        logger.warning("InspectAI component failed: %s", component, exc_info=False)
        return ApiError(
            503, f"{component}_unavailable", "The requested component is unavailable."
        )
