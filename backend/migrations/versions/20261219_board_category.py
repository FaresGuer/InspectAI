"""Keep the matched PCB view with each inspection. Older scans remain unassigned."""

import sqlalchemy as sa
from alembic import op

revision = "20261219_board"
down_revision = "20261215_m5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Allow a recorded view on new scans without relabeling historical data."""
    op.add_column(
        "inspections", sa.Column("board_category", sa.String(4), nullable=True)
    )


def downgrade() -> None:
    """Remove the view field when rolling back the schema."""
    op.drop_column("inspections", "board_category")
