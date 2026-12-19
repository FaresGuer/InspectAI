"""SQLAlchemy queries for API workflows."""

from datetime import UTC, date, datetime, time, timedelta
from uuid import UUID

from sqlalchemy import Date, cast, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from inspectai_backend.contracts import ActivityDay, ModelInfo
from inspectai_backend.database import Document, Inspection, ModelVersion, Report
from inspectai_rag.contracts import SourceKind


def register_model(db: Session, model: ModelInfo) -> None:
    """Register a calibrated model version once even across concurrent requests."""
    db.execute(
        insert(ModelVersion)
        .values(**model.model_dump(exclude={"board_category"}))
        .on_conflict_do_nothing(index_elements=[ModelVersion.id])
    )


def inspections(db: Session, limit: int, offset: int) -> list[Inspection]:
    """Return a deterministic page of newest inspections."""
    statement = (
        select(Inspection)
        .order_by(Inspection.created_at.desc(), Inspection.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(statement))


def latest_report(db: Session, inspection_id: UUID) -> Report | None:
    """Return the newest report for the inspection."""
    return db.scalar(
        select(Report)
        .where(Report.inspection_id == inspection_id)
        .order_by(Report.created_at.desc(), Report.id.desc())
        .limit(1)
    )


def documents(db: Session, limit: int, offset: int) -> list[Document]:
    """Return the active document catalog with stable ordering."""
    return list(
        db.scalars(
            select(Document)
            .where(Document.deleted_at.is_(None))
            .order_by(Document.created_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        )
    )


def active_document_paths(
    db: Session, source_kind: SourceKind, requested: list[str] | None
) -> dict[str, str]:
    """Scope retrieval to committed and visible documents of the requested kind."""
    statement = select(Document.id, Document.path).where(
        Document.deleted_at.is_(None), Document.source_kind == source_kind
    )
    if requested is not None:
        statement = statement.where(Document.id.in_(requested))
    return {document_id: path for document_id, path in db.execute(statement)}


def mark_deleted(db: Session, document: Document) -> None:
    """Hide a document before attempting cleanup of files and vectors."""
    if document.deleted_at is None:
        document.deleted_at = datetime.now(UTC)
        db.commit()


def analytics(db: Session) -> dict:
    """Calculate observed outcomes without inferring defect types or accuracy."""
    total, anomalous, average_latency = db.execute(
        select(
            func.count(Inspection.id),
            func.count(Inspection.id).filter(Inspection.classification == "anomalous"),
            func.avg(Inspection.latency_ms),
        )
    ).one()
    return {
        "total_inspections": total,
        "normal_inspections": total - anomalous,
        "anomalous_inspections": anomalous,
        "anomaly_rate": anomalous / total if total else None,
        "average_latency_ms": average_latency,
        "total_reports": db.scalar(select(func.count(Report.id))),
        "total_documents": db.scalar(
            select(func.count(Document.id)).where(Document.deleted_at.is_(None))
        ),
    }


def inspection_activity(db: Session, days: int, today: date) -> list[ActivityDay]:
    """Count outcomes in every day of a bounded UTC calendar window."""
    start = today - timedelta(days=days - 1)
    day_column = cast(func.timezone("UTC", Inspection.created_at), Date)
    rows = db.execute(
        select(
            day_column,
            func.count(),
            func.count().filter(Inspection.classification == "anomalous"),
        )
        .where(
            Inspection.created_at >= datetime.combine(start, time.min, UTC),
            Inspection.created_at
            < datetime.combine(today + timedelta(days=1), time.min, UTC),
        )
        .group_by(day_column)
    )
    counts = {day: (total - anomalous, anomalous) for day, total, anomalous in rows}
    activity = []
    for offset in range(days):
        day = start + timedelta(days=offset)
        normal, anomalous = counts.get(day, (0, 0))
        activity.append(ActivityDay(date=day, normal=normal, anomalous=anomalous))
    return activity
