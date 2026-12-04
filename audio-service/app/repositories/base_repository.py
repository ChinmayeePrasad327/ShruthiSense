
from typing import Generic, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import Base


ModelType = TypeVar(
    "ModelType",
    bound=Base
)


class BaseRepository(Generic[ModelType]):

    def __init__(
        self,
        db: Session,
        model: type[ModelType]
    ):

        self.db = db
        self.model = model

    def create(self, **data) -> ModelType:

        entity = self.model(**data)

        self.db.add(entity)
        self.db.flush()

        return entity

    def get(self, entity_id: str):

        return self.db.get(
            self.model,
            entity_id
        )

    def require(self, entity_id: str):

        entity = self.get(entity_id)

        if entity is None:

            raise LookupError(
                f"{self.model.__name__} "
                f"{entity_id} not found."
            )

        return entity

    def list(
        self,
        offset: int = 0,
        limit: int = 50
    ):

        if offset < 0:
            raise ValueError(
                "Offset cannot be negative."
            )

        if not 1 <= limit <= 100:
            raise ValueError(
                "Limit must be between 1 and 100."
            )

        statement = (
            select(self.model)
            .order_by(
                self.model.created_at.desc(),
                self.model.id.desc()
            )
            .offset(offset)
            .limit(limit)
        )

        return list(
            self.db.scalars(statement).all()
        )

    def delete(self, entity_id: str):

        entity = self.require(entity_id)

        self.db.delete(entity)
        self.db.flush()
