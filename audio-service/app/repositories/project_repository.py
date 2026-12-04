from sqlalchemy import select, func
from sqlalchemy.orm import Session

from app.models import Project
from app.repositories.base_repository import (
    BaseRepository
)


class ProjectRepository(
    BaseRepository[Project]
):

    def __init__(self, db: Session):

        super().__init__(db, Project)

    def create_project(
        self,
        name: str,
        description: str | None = None
    ):

        name = name.strip()

        if not name:
            raise ValueError(
                "Project name cannot be empty."
            )

        if len(name) > 150:
            raise ValueError(
                "Project name is too long."
            )

        return self.create(
            name=name,
            description=description
        )

    def rename(
        self,
        project_id: str,
        name: str
    ):

        project = self.require(project_id)

        name = name.strip()

        if not name or len(name) > 150:

            raise ValueError(
                "Invalid project name."
            )

        project.name = name

        self.db.flush()

        return project
    def count(self) -> int:
        return self.db.scalar(
        select(func.count()).select_from(Project)
    ) or 0