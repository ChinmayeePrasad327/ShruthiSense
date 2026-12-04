
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from app.models import Recording

from app.repositories.base_repository import (
    BaseRepository
)


class RecordingRepository(
    BaseRepository[Recording]
):

    def __init__(self, db: Session):

        super().__init__(db, Recording)

    def create_recording(
        self,
        project_id: str,
        original_filename: str,
        original_path: str,
        recording_mode: str = "solo",
        **metadata
    ):

        if recording_mode not in {
            "solo",
            "accompanied"
        }:

            raise ValueError(
                "Invalid recording mode."
            )

        return self.create(
            project_id=project_id,
            original_filename=original_filename,
            original_path=original_path,
            recording_mode=recording_mode,
            **metadata
        )

    def list_by_project(
        self,
        project_id: str,
        offset: int = 0,
        limit: int = 50
    ):

        if offset < 0 or not 1 <= limit <= 100:

            raise ValueError(
                "Invalid pagination."
            )

        statement = (
            select(Recording)
            .where(
                Recording.project_id == project_id
            )
            .order_by(
                Recording.created_at.desc(),
                Recording.id.desc()
            )
            .offset(offset)
            .limit(limit)
        )

        return list(
            self.db.scalars(statement).all()
        )
    def count_by_project(
    self,
    project_id: str
) -> int:

        statement = (
        select(func.count())
        .select_from(Recording)
        .where(
            Recording.project_id == project_id
        )
    )

        return self.db.scalar(statement) or 0