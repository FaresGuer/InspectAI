"""Create M5 backend tables"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261215_m5"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this revision."""
    op.create_table(
        "documents",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("provenance", sa.String(length=500), nullable=False),
        sa.Column("source_kind", sa.String(length=16), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "source_kind IN ('technical', 'synthetic') AND chunk_count > 0",
            name="ck_documents_source",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_documents_created_at_id", "documents", ["created_at", "id"], unique=False
    )
    op.create_table(
        "model_versions",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("algorithm", sa.String(length=32), nullable=False),
        sa.Column("checkpoint_sha256", sa.String(length=64), nullable=False),
        sa.Column("image_threshold", sa.Float(precision=53), nullable=False),
        sa.Column("pixel_threshold", sa.Float(precision=53), nullable=False),
        sa.Column("score_semantics", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "image_threshold >= 0 AND pixel_threshold >= 0",
            name="ck_model_versions_thresholds",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "inspections",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("model_id", sa.String(length=64), nullable=False),
        sa.Column("image_name", sa.String(length=200), nullable=False),
        sa.Column("image_path", sa.Text(), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("input_sha256", sa.String(length=64), nullable=False),
        sa.Column("classification", sa.String(length=16), nullable=False),
        sa.Column("anomaly_score", sa.Float(precision=53), nullable=False),
        sa.Column("image_threshold", sa.Float(precision=53), nullable=False),
        sa.Column("pixel_threshold", sa.Float(precision=53), nullable=False),
        sa.Column("score_semantics", sa.Text(), nullable=False),
        sa.Column("latency_ms", sa.Float(precision=53), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("above_threshold_pixels", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(classification = 'anomalous' AND anomaly_score > image_threshold) OR "
            "(classification = 'normal' AND anomaly_score <= image_threshold)",
            name="ck_inspections_classification",
        ),
        sa.CheckConstraint(
            "anomaly_score >= 0 AND image_threshold >= 0 AND pixel_threshold >= 0 "
            "AND latency_ms >= 0 AND width > 0 AND height > 0 "
            "AND above_threshold_pixels BETWEEN 0 AND width * height",
            name="ck_inspections_measurements",
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["model_versions.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_inspections_created_at_id",
        "inspections",
        ["created_at", "id"],
        unique=False,
    )
    op.create_index(
        "ix_inspections_model_id", "inspections", ["model_id"], unique=False
    )
    op.create_table(
        "reports",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("inspection_id", sa.Uuid(), nullable=False),
        sa.Column("evidence_status", sa.String(length=20), nullable=False),
        sa.Column("observation", sa.Text(), nullable=False),
        sa.Column("question", sa.String(length=1000), nullable=True),
        sa.Column("answer", sa.Text(), nullable=True),
        sa.Column("citations", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "evidence_status IN ('inspection_only', 'grounded', 'abstained', "
            "'unavailable') AND jsonb_typeof(citations) = 'array'",
            name="ck_reports_evidence",
        ),
        sa.ForeignKeyConstraint(
            ["inspection_id"],
            ["inspections.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_reports_inspection_created_at",
        "reports",
        ["inspection_id", "created_at", "id"],
        unique=False,
    )


def downgrade() -> None:
    """Revert this revision."""
    op.drop_index("ix_reports_inspection_created_at", table_name="reports")
    op.drop_table("reports")
    op.drop_index("ix_inspections_model_id", table_name="inspections")
    op.drop_index("ix_inspections_created_at_id", table_name="inspections")
    op.drop_table("inspections")
    op.drop_table("model_versions")
    op.drop_index("ix_documents_created_at_id", table_name="documents")
    op.drop_table("documents")
