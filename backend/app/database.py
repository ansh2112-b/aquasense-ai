"""SQLAlchemy 2.0 database engine, session management, and initialization."""

from collections.abc import Generator
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import ARTIFACTS_DIR, DATA_DIR, UPLOADS_DIR, settings


def ensure_runtime_dirs() -> None:
    """Ensure local storage directories exist before DB or file operations."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "csv_imports").mkdir(parents=True, exist_ok=True)


ensure_runtime_dirs()

is_sqlite = settings.database_url.startswith("sqlite")
connect_args = {"check_same_thread": False} if is_sqlite else {}

engine = create_engine(
    settings.database_url,
    connect_args=connect_args,
    future=True,
)

if is_sqlite:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    class_=Session,
)


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""


def _migrate_sqlite_columns() -> None:
    """Safely add Phase 3 nullable columns to existing SQLite tables if missing."""
    if not is_sqlite:
        return
    inspector = inspect(engine)
    if "water_quality_readings" not in inspector.get_table_names():
        return
    existing = {c["name"] for c in inspector.get_columns("water_quality_readings")}
    additions = {
        "depth_category": "VARCHAR(32) NOT NULL DEFAULT 'Surface'",
        "import_batch": "VARCHAR(120)",
        "total_p": "FLOAT",
        "ammonia": "FLOAT",
        "specific_conductivity": "FLOAT",
        "turbidity": "FLOAT",
        "secchi_depth": "FLOAT",
    }
    with engine.begin() as conn:
        for col, ddl in additions.items():
            if col not in existing:
                conn.execute(text(f"ALTER TABLE water_quality_readings ADD COLUMN {col} {ddl}"))
        # Enforce duplicate protection index on existing DBs
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_station_date_depth "
                "ON water_quality_readings (station_id, recorded_date, depth_category)"
            )
        )


def init_db() -> None:
    """Create database tables if missing and apply safe Phase 3 column migrations."""
    from app import models  # noqa: F401  # Ensure all models are registered on Base.metadata

    Base.metadata.create_all(bind=engine)
    _migrate_sqlite_columns()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
