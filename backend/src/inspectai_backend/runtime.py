"""Lazy adapters for the independently usable vision and RAG engines."""

import base64
from _thread import LockType
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from inspectai_backend.config import Settings
from inspectai_backend.contracts import (
    EnsembleDetails,
    ModelInfo,
    ReviewLayer,
    ReviewMode,
    VisualReview,
)
from inspectai_backend.uploads import ApiError
from inspectai_rag.config import RagSettings
from inspectai_rag.contracts import (
    ABSTENTION,
    GroundedAnswer,
    InspectionContext,
    SourceKind,
)

if TYPE_CHECKING:
    from inspectai_ml.inference import InferenceEngine, Prediction
    from inspectai_ml.routing import BoardRouter
    from inspectai_ml.screening import ScreeningEngine
    from inspectai_rag.embeddings import SentenceEmbedder
    from inspectai_rag.index import DocumentIndex, Evidence


@contextmanager
def available(lock: LockType, service: str) -> Iterator[None]:
    """Admit one operation at a time without accumulating an inference queue."""
    if not lock.acquire(blocking=False):
        raise ApiError(503, "service_busy", f"{service} is busy. Retry shortly.")
    try:
        yield
    finally:
        lock.release()


class VisionRuntime:
    """Cache a checksum-verified calibrated model in the API process."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.lock = Lock()
        self._engine: InferenceEngine | None = None
        self._router: BoardRouter | None = None
        self._screening: dict[ReviewMode, ScreeningEngine] = {}

    def _reviewer(self, mode: ReviewMode) -> "ScreeningEngine":
        from inspectai_ml.screening import FRAME, ScreeningEngine
        from inspectai_ml.screening_tiles import DINO

        if mode not in self._screening:
            directory = (
                self.settings.ml_solder_dir
                if mode == "solder"
                else self.settings.ml_screening_dir
            )
            engine = ScreeningEngine(directory, self.settings.ml_device)
            if (engine.model.profile in (FRAME, DINO)) != (mode == "solder"):
                raise ValueError("Incorrect review model for this mode")
            self._screening[mode] = engine
        return self._screening[mode]

    def visual_review(self, image: Path, mode: ReviewMode) -> VisualReview:
        """Render bounded previews in a common frame, even for EXIF-tagged photos."""
        import cv2
        import numpy as np

        from inspectai_ml.dataset import CATEGORIES, _read_image
        from inspectai_ml.screening import UnusablePhoto
        from inspectai_ml.screening_ensemble import PROFILE, ScreeningEnsemble

        rgb = _read_image(image)
        ensemble = None
        try:
            if mode == "ensemble":
                ensemble = ScreeningEnsemble(
                    self._reviewer("board"), self._reviewer("solder")
                )
                if ensemble.config["sources"] != list(CATEGORIES):
                    raise ValueError("Serving requires all-view models")
                result, board, solder = ensemble.review(rgb)
            else:
                result = self._reviewer(mode).predict_rgb(rgb)
        except UnusablePhoto as error:
            raise ApiError(422, "unusable_photo", str(error)) from error

        def encode(extension: str, array: np.ndarray) -> str:
            ok, buffer = cv2.imencode(extension, array)
            if not ok:
                raise ValueError("Screening preview unavailable")
            return base64.b64encode(buffer).decode("ascii")

        height, width = result.mask.shape
        scale = min(1.0, 1024 / max(height, width))
        size = (round(width * scale), round(height * scale))
        photo = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)

        def encode_mask(mask: np.ndarray) -> str:
            preview = cv2.resize(
                mask.astype(np.float32), size, interpolation=cv2.INTER_AREA
            )
            return encode(".png", (preview > 0).astype(np.uint8) * 255)

        def layer(pred: "Prediction", kind: ReviewMode) -> ReviewLayer:
            config = (
                {"profile": PROFILE}
                if kind == "ensemble"
                else self._screening[kind].metadata["config"]
            )
            scores = cv2.resize(pred.anomaly_map, size, interpolation=cv2.INTER_AREA)
            intensity = np.clip(scores * (127.5 / pred.pixel_threshold), 0, 255)
            heat = cv2.applyColorMap(intensity.astype(np.uint8), cv2.COLORMAP_TURBO)
            return ReviewLayer(
                mode=kind,
                profile=config["profile"],
                variant=config.get("variant"),
                model_id=pred.model_id,
                score=pred.anomaly_score,
                reference_threshold=pred.image_threshold,
                pixel_threshold=pred.pixel_threshold,
                highlighted_pixels=int(pred.mask.sum()),
                latency_ms=pred.latency_ms,
                heatmap_png=encode(".png", heat),
                mask_png=encode_mask(pred.mask),
            )

        details = None
        if ensemble is not None:
            agreement = board.mask & solder.mask
            details = EnsembleDetails(
                board=layer(board, "board"),
                solder=layer(solder, "solder"),
                board_weight=ensemble.board_weight,
                agreement_pixels=int(agreement.sum()),
                agreement_png=encode_mask(agreement),
            )
        return VisualReview(
            **layer(result, mode).model_dump(),
            ensemble=details,
            width=width,
            height=height,
            original_jpeg=encode(".jpg", cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)),
        )

    def engine(self) -> "InferenceEngine":
        """Load the configured model on first use."""
        from inspectai_ml.inference import InferenceEngine

        if self._engine is None:
            self._engine = InferenceEngine(
                self.settings.ml_artifact_dir, device=self.settings.ml_device
            )
        return self._engine

    def router(self) -> "BoardRouter | None":
        """Enable automatic selection only for a complete configured model set."""
        if self.settings.ml_board_models_dir is not None and self._router is None:
            from inspectai_ml.routing import BoardRouter

            self._router = BoardRouter(
                self.engine(),
                self.settings.ml_board_models_dir,
                self.settings.ml_device,
            )
        return self._router

    def models(self) -> list[ModelInfo]:
        """Describe every active artifact without running identification."""
        router = self.router()
        if router is None:
            return [self.model()]
        return [self.model(engine) for engine in router.engines.values()]

    def model(self, engine: "InferenceEngine | None" = None) -> ModelInfo:
        """Describe exactly the artifact used for prediction."""
        metadata = (engine or self.engine()).metadata
        return ModelInfo(
            id=metadata["model_id"],
            board_category=metadata.get("category", "pcb1"),
            algorithm=metadata["algorithm"],
            checkpoint_sha256=metadata["checkpoint_sha256"],
            image_threshold=metadata["image_calibration"]["threshold"],
            pixel_threshold=metadata["pixel_calibration"]["threshold"],
            score_semantics=metadata["transforms"]["score_semantics"],
        )

    def predict(self, image: Path, output: Path) -> dict:
        """Run calibrated inference and write the visualizations."""
        from inspectai_ml.inference import save_prediction
        from inspectai_ml.model_config import BoardNotFound

        try:
            router = self.router()
            if router is not None:
                _, prediction = router.predict(image)
            else:
                prediction = self.engine().predict(image)
        except BoardNotFound as error:
            if self.settings.ml_board_models_dir is not None:
                raise ApiError(
                    422,
                    "unsupported_board",
                    "No unique match for PCB1–PCB4. Show one supported board "
                    "straight on with all edges and connectors visible.",
                ) from error
            raise ApiError(
                422,
                "board_not_found",
                "Photograph one supported board straight on. Include all four "
                "edges and the connectors on a contrasting surface.",
            ) from error
        return save_prediction(prediction, image, output)


class RagRuntime:
    """Reuse the encoder and serialize operations on embedded Qdrant."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.lock = Lock()
        self._configuration: RagSettings | None = None
        self._embedder: SentenceEmbedder | None = None

    def configuration(self) -> RagSettings:
        """Load optional RAG settings when a document operation needs them."""
        if self._configuration is None:
            self._configuration = RagSettings(
                qdrant_path=self.settings.api_qdrant_path,
                max_upload_size_mb=self.settings.max_upload_size_mb,
            )
        return self._configuration

    @contextmanager
    def index(
        self,
        passage_filter: Callable[[list["Evidence"]], list["Evidence"]] | None = None,
    ) -> Iterator["DocumentIndex"]:
        """Open the local index in the current worker thread and release its lock."""
        from inspectai_rag.embeddings import SentenceEmbedder
        from inspectai_rag.index import DocumentIndex

        settings = self.configuration()
        if self._embedder is None:
            self._embedder = SentenceEmbedder(
                settings.embedding_model_dir,
                settings.embedding_device,
                settings.embedding_model,
            )
        index = DocumentIndex(
            settings.qdrant_path,
            settings.qdrant_collection,
            self._embedder,
            chunk_size=settings.rag_chunk_size,
            overlap=settings.rag_chunk_overlap,
            max_bytes=settings.max_upload_size_mb * 1024**2,
            rerank_pool=settings.rag_rerank_pool,
            passage_filter=passage_filter,
        )
        try:
            yield index
        finally:
            index.close()

    def answer(
        self,
        question: str,
        context: InspectionContext,
        document_ids: tuple[str, ...],
        source_kind: SourceKind,
        *,
        path_for: Callable[[str], Path] | None = None,
    ) -> GroundedAnswer:
        """Call the existing grounded retrieval and citation validation pipeline."""
        if not document_ids:
            return GroundedAnswer(
                answer=ABSTENTION,
                abstained=True,
                reason="no_relevant_sources",
                observations=context.observations,
            )
        from inspectai_rag.answer import OllamaProvider, ask
        from inspectai_rag.layout import filter_contents

        settings = self.configuration()

        def provider(model: str) -> OllamaProvider:
            return OllamaProvider(
                settings.ollama_base_url,
                model,
                settings.ollama_timeout_seconds,
                num_gpu=settings.ollama_num_gpu,
            )

        verifier = (
            provider(settings.rag_verifier_model)
            if settings.rag_verifier_model
            else None
        )
        passage_filter = (
            partial(filter_contents, path_for=path_for)
            if path_for is not None
            else None
        )
        with self.index(passage_filter) as index:
            return ask(
                index,
                provider(settings.ollama_model),
                question,
                limit=settings.rag_top_k,
                min_score=settings.rag_min_score,
                context=context,
                document_ids=document_ids,
                source_kind=source_kind,
                sentence_limit=settings.rag_sentence_limit,
                verifier=verifier,
                min_question_coverage=settings.rag_min_question_coverage,
                fallback=settings.rag_rerank_pool == 0,
            ).answer
