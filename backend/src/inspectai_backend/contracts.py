"""Validated HTTP request and response types for the M5 API."""

from datetime import date, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, computed_field

from inspectai_rag.contracts import Citation, SourceKind

Question = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=1000, pattern=r"^[^\x00]+$"
    ),
]
DocumentId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Classification = Literal["normal", "anomalous"]
BoardCategory = Literal["pcb1", "pcb2", "pcb3", "pcb4"]
ReviewMode = Literal["board", "solder", "ensemble"]
EvidenceStatus = Literal["inspection_only", "grounded", "abstained", "unavailable"]
InspectionFile = Literal["image", "overlay", "heatmap", "mask"]


class ModelInfo(BaseModel):
    """The configured calibrated inference artifact."""

    id: str
    board_category: BoardCategory | None = None
    algorithm: str
    checkpoint_sha256: str
    image_threshold: float
    pixel_threshold: float
    score_semantics: str


class ReviewLayer(BaseModel):
    """One response and its bounded previews in the original photo coordinates."""

    model_id: str
    mode: ReviewMode
    profile: str
    variant: str | None = None
    score: float
    reference_threshold: float
    pixel_threshold: float
    highlighted_pixels: int
    latency_ms: float
    heatmap_png: str
    mask_png: str


class EnsembleDetails(BaseModel):
    """Original layers and exact intersection of their source-space masks."""

    board: ReviewLayer
    solder: ReviewLayer
    board_weight: float = Field(gt=0, lt=1)
    agreement_pixels: int = Field(ge=0)
    agreement_png: str


class VisualReview(ReviewLayer):
    """Temporary manual-review evidence without an inspection verdict."""

    review_only: Literal[True] = True
    width: int
    height: int
    original_jpeg: str
    ensemble: EnsembleDetails | None = None


class InspectionResult(BaseModel):
    """An inspection and its measured evidence."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: str
    board_category: BoardCategory | None = None
    image_name: str
    classification: Classification
    anomaly_score: float
    image_threshold: float
    pixel_threshold: float
    score_semantics: str
    latency_ms: float
    width: int
    height: int
    above_threshold_pixels: int
    created_at: datetime

    @computed_field
    @property
    def files(self) -> dict[InspectionFile, str]:
        """Provide URLs for the source and prediction visualizations."""
        base = f"/api/v1/inspections/{self.id}/files"
        return {
            "image": f"{base}/image",
            "overlay": f"{base}/overlay",
            "heatmap": f"{base}/heatmap",
            "mask": f"{base}/mask",
        }


class ReportRequest(BaseModel):
    """Optionally request a document-grounded answer with the report."""

    model_config = ConfigDict(extra="forbid")

    question: Question | None = None
    source_kind: SourceKind = "technical"


class ReportResult(BaseModel):
    """A saved inspection observation and an optional cited answer."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    inspection_id: UUID
    evidence_status: EvidenceStatus
    observation: str
    question: str | None
    answer: str | None
    citations: list[Citation]
    created_at: datetime


class InspectionDetail(InspectionResult):
    """Inspection evidence with the most recently generated report."""

    latest_report: ReportResult | None


class DocumentResult(BaseModel):
    """Metadata for a PDF registered and indexed by this API."""

    model_config = ConfigDict(from_attributes=True)

    id: DocumentId
    name: str
    provenance: str
    source_kind: SourceKind
    chunk_count: int
    created_at: datetime


class ChatRequest(BaseModel):
    """A bounded question and optional persisted inspection or document scope."""

    model_config = ConfigDict(extra="forbid")

    question: Question
    inspection_id: UUID | None = None
    document_ids: list[DocumentId] | None = Field(
        default=None, min_length=1, max_length=30
    )
    source_kind: SourceKind = "technical"


class AnalyticsSummary(BaseModel):
    """Observed inspection counts and measured inference latency."""

    total_inspections: int
    normal_inspections: int
    anomalous_inspections: int
    anomaly_rate: float | None
    average_latency_ms: float | None
    total_reports: int
    total_documents: int


class ActivityDay(BaseModel):
    """Persisted inspection outcomes for a UTC calendar day."""

    date: date
    normal: int
    anomalous: int
