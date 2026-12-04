
from sqlalchemy import inspect

from app.db.base import Base
from app.db.session import engine

# Import entities to register table metadata.
import app.models


def init_db():

    Base.metadata.create_all(
        bind=engine
    )

    inspector = inspect(engine)

    tables = inspector.get_table_names()

    print("\nDatabase initialized.")

    print("\nRegistered tables:")

    for table in sorted(tables):
        print(f"  - {table}")

    print("\nTotal tables:", len(tables))


if __name__ == "__main__":
    init_db()
