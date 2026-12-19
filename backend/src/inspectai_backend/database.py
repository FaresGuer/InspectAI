"""Relational model for inspections, reports, and the document catalog."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """InspectAI's PostgreSQL schema metadata."""


class ModelVersion(Base):
    """Calibrated artifact identity as used for inference."""

    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    algorithm: Mapped[str] = mapped_column(String(32))
    checkpoint_sha256: Mapped[str] = mapped_column(String(64))
    image_threshold: Mapped[float] = mapped_column(Float(53))
    pixel_threshold: Mapped[float] = mapped_column(Float(53))
    score_semantics: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "image_threshold >= 0 AND pixel_threshold >= 0",
            name="ck_model_versions_thresholds",
        ),
    )


class Inspection(Base):
    """One calibrated prediction and paths beneath managed upload storage."""

    __tablename__ = "inspections"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"))
    board_category: Mapped[str | None] = mapped_column(String(4))
    image_name: Mapped[str] = mapped_column(String(200))
    image_path: Mapped[str] = mapped_column(Text)
    artifact_path: Mapped[str] = mapped_column(Text)
    input_sha256: Mapped[str] = mapped_column(String(64))
    classification: Mapped[str] = mapped_column(String(16))
    anomaly_score: Mapped[float] = mapped_column(Float(53))
    image_threshold: Mapped[float] = mapped_column(Float(53))
    pixel_threshold: Mapped[float] = mapped_column(Float(53))
    score_semantics: Mapped[str] = mapped_column(Text)
    latency_ms: Mapped[float] = mapped_column(Float(53))
    width: Mapped[int]
    height: Mapped[int]
    above_threshold_pixels: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "(classification = 'anomalous' AND anomaly_score > image_threshold) OR "
            "(classification = 'normal' AND anomaly_score <= image_threshold)",
            name="ck_inspections_classification",
        ),
        CheckConstraint(
            "anomaly_score >= 0 AND image_threshold >= 0 AND pixel_threshold >= 0 "
            "AND latency_ms >= 0 AND width > 0 AND height > 0 "
            "AND above_threshold_pixels BETWEEN 0 AND width * height",
            name="ck_inspections_measurements",
        ),
        Index("ix_inspections_created_at_id", "created_at", "id"),
        Index("ix_inspections_model_id", "model_id"),
    )


class Document(Base):
    """Uploaded PDF identity and provenance, with retryable deletion state."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    path: Mapped[str] = mapped_column(Text)
    provenance: Mapped[str] = mapped_column(String(500))
    source_kind: Mapped[str] = mapped_column(String(16))
    chunk_count: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "source_kind IN ('technical', 'synthetic') AND chunk_count > 0",
            name="ck_documents_source",
        ),
        Index("ix_documents_created_at_id", "created_at", "id"),
    )


class Report(Base):
    """Historical inspection snapshot with optional validated excerpts."""

    __tablename__ = "reports"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    inspection_id: Mapped[UUID] = mapped_column(ForeignKey("inspections.id"))
    evidence_status: Mapped[str] = mapped_column(String(20))
    observation: Mapped[str] = mapped_column(Text)
    question: Mapped[str | None] = mapped_column(String(1000))
    answer: Mapped[str | None] = mapped_column(Text)
    citations: Mapped[list[dict]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "evidence_status IN ('inspection_only', 'grounded', 'abstained', "
            "'unavailable') AND jsonb_typeof(citations) = 'array'",
            name="ck_reports_evidence",
        ),
        Index("ix_reports_inspection_created_at", "inspection_id", "created_at", "id"),
    )
