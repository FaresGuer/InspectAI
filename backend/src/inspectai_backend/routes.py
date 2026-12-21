"""Typed versioned routes for inspection, documents, and copilot workflows."""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from inspectai_backend import repositories, services
from inspectai_backend.contracts import (
    ActivityDay,
    AnalyticsSummary,
    ChatRequest,
    DocumentId,
    DocumentResult,
    InspectionDetail,
    InspectionFile,
    InspectionResult,
    ModelInfo,
    ReportRequest,
    ReportResult,
    ReviewMode,
    VisualReview,
)
from inspectai_backend.uploads import IMAGE_TYPES, ApiError
from inspectai_rag.contracts import GroundedAnswer, SourceKind

router = APIRouter()
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=1_000_000)]


def session(request: Request) -> Iterator[Session]:
    """Close and roll back uncommitted work after each request."""
    with request.app.state.sessions() as db:
        yield db


def workflows(request: Request) -> services.Workflows:
    """Get the local application services."""
    return request.app.state.workflows


Database = Annotated[Session, Depends(session)]
Workflows = Annotated[services.Workflows, Depends(workflows)]


@router.get("/models", tags=["models"])
def models(work: Workflows) -> list[ModelInfo]:
    """Return the configured calibrated inference models and PCB categories."""
    return work.models()


@router.post("/visual-review", tags=["inspections"])
def visual_review(
    file: Annotated[UploadFile, File()],
    work: Workflows,
    response: Response,
    mode: ReviewMode = "board",
) -> VisualReview:
    """Screen a photo without a board reference or a persisted inspection."""
    response.headers["Cache-Control"] = "no-store"
    return work.visual_review(file, mode)


@router.post(
    "/inspections/auto",
    tags=["inspections"],
    responses={201: {"model": InspectionResult}},
    response_model=VisualReview,
)
def auto_inspect(
    file: Annotated[UploadFile, File()],
    db: Database,
    work: Workflows,
    response: Response,
) -> VisualReview | Response:
    """Upload once, saving only a uniquely matched inspection."""
    result = work.inspect(db, file, automatic=True)
    if isinstance(result, VisualReview):
        response.headers["Cache-Control"] = "no-store"
        return result
    return Response(
        content=InspectionResult.model_validate(result).model_dump_json(),
        status_code=201,
        media_type="application/json",
    )


@router.post("/inspections", status_code=201, tags=["inspections"])
def inspect(
    file: Annotated[UploadFile, File()], db: Database, work: Workflows
) -> InspectionResult:
    """Inspect a JPEG or PNG and persist its evidence."""
    return InspectionResult.model_validate(work.inspect(db, file))


@router.get("/inspections", tags=["inspections"])
def inspections(
    db: Database,
    limit: Limit = 20,
    offset: Offset = 0,
) -> list[InspectionResult]:
    """List saved inspections with pagination."""
    return [
        InspectionResult.model_validate(row)
        for row in repositories.inspections(db, limit, offset)
    ]


@router.get("/inspections/{inspection_id}", tags=["inspections"])
def inspection(inspection_id: UUID, db: Database) -> InspectionDetail:
    """Return the saved evidence and latest report."""
    row = services.inspection(db, inspection_id)
    latest = repositories.latest_report(db, inspection_id)
    result = InspectionResult.model_validate(row)
    return InspectionDetail(
        **result.model_dump(exclude={"files"}),
        latest_report=ReportResult.model_validate(latest) if latest else None,
    )


@router.get(
    "/inspections/{inspection_id}/files/{kind}",
    response_class=FileResponse,
    tags=["inspections"],
)
def inspection_file(
    inspection_id: UUID, kind: InspectionFile, db: Database, work: Workflows
) -> FileResponse:
    """Serve a persisted inspection image or visualization."""
    path = work.inspection_file(services.inspection(db, inspection_id), kind)
    return FileResponse(
        path,
        media_type=IMAGE_TYPES[path.suffix.lower()][0],
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.post(
    "/inspections/{inspection_id}/report", status_code=201, tags=["inspections"]
)
def report(
    inspection_id: UUID,
    db: Database,
    work: Workflows,
    request: ReportRequest | None = None,
) -> ReportResult:
    """Generate and save an inspection report with optional document evidence."""
    row = services.inspection(db, inspection_id)
    return ReportResult.model_validate(work.report(db, row, request or ReportRequest()))


@router.post(
    "/documents",
    status_code=201,
    responses={200: {"model": DocumentResult}},
    tags=["documents"],
)
def upload_document(
    file: Annotated[UploadFile, File()],
    provenance: Annotated[str, Form(min_length=1, max_length=500)],
    source_kind: Annotated[SourceKind, Form()],
    db: Database,
    work: Workflows,
    response: Response,
) -> DocumentResult:
    """Register and index a PDF or return its existing metadata."""
    provenance = provenance.strip()
    if not provenance or "\x00" in provenance:
        raise ApiError(422, "invalid_provenance", "Provide the document provenance.")
    row, created = work.upload_document(db, file, provenance, source_kind)
    response.status_code = 201 if created else 200
    return DocumentResult.model_validate(row)


@router.get("/documents", tags=["documents"])
def documents(
    db: Database, limit: Limit = 20, offset: Offset = 0
) -> list[DocumentResult]:
    """List active documents with pagination."""
    return [
        DocumentResult.model_validate(row)
        for row in repositories.documents(db, limit, offset)
    ]


@router.delete("/documents/{document_id}", status_code=204, tags=["documents"])
def delete_document(document_id: DocumentId, db: Database, work: Workflows) -> Response:
    """Remove a document from the catalog, index, and managed storage."""
    work.delete_document(db, document_id)
    return Response(status_code=204)


@router.post("/copilot/chat", tags=["copilot"])
def chat(request: ChatRequest, db: Database, work: Workflows) -> GroundedAnswer:
    """Answer with validated source excerpts or abstain."""
    row = (
        services.inspection(db, request.inspection_id)
        if request.inspection_id
        else None
    )
    return work.chat(
        db, request.question, request.source_kind, row, request.document_ids
    )


@router.get("/analytics/summary", tags=["analytics"])
def analytics(db: Database) -> AnalyticsSummary:
    """Summarize stored inspections, reports, and active documents."""
    return AnalyticsSummary.model_validate(repositories.analytics(db))


@router.get("/analytics/activity", tags=["analytics"])
def inspection_activity(
    db: Database, days: Annotated[int, Query(ge=1, le=30)] = 7
) -> list[ActivityDay]:
    """Return daily inspection counts, including days without inspections."""
    return repositories.inspection_activity(db, days, datetime.now(UTC).date())
