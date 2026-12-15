"""Run the schema migrations against InspectAI's configured PostgreSQL database."""

from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from inspectai_backend.config import Settings
from inspectai_backend.database import Base


def migrate() -> None:
    """Generate standalone PostgreSQL SQL or migrate an existing database."""
    if context.is_offline_mode():
        context.configure(dialect_name="postgresql", target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = create_engine(
        Settings().database_url, poolclass=NullPool, hide_parameters=True
    )
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=Base.metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


migrate()
