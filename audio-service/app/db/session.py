
import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATABASE_DIR = (
    PROJECT_ROOT / "storage" / "database"
)

DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATABASE_PATH = (
    DATABASE_DIR / "shrutisense.db"
)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{DATABASE_PATH.as_posix()}"
)

IS_SQLITE = DATABASE_URL.startswith("sqlite")

connect_args = {}

if IS_SQLITE:

    connect_args = {
        "check_same_thread": False,
        "timeout": 30
    }


engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
    echo=False
)


if IS_SQLITE:

    @event.listens_for(engine, "connect")
    def configure_sqlite(
        dbapi_connection,
        connection_record
    ):

        cursor = dbapi_connection.cursor()

        cursor.execute(
            "PRAGMA foreign_keys=ON"
        )

        cursor.execute(
            "PRAGMA busy_timeout=30000"
        )

        cursor.execute(
            "PRAGMA journal_mode=WAL"
        )

        cursor.close()


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)


def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
