
from app.db.session import SessionLocal

from app.repositories.project_repository import (
    ProjectRepository
)

from app.repositories.recording_repository import (
    RecordingRepository
)

from app.repositories.job_repository import (
    JobRepository
)

from app.repositories.asset_repository import (
    AnalysisRepository,
    StemRepository,
    ExportRepository
)


class UnitOfWork:

    def __init__(
        self,
        session_factory=SessionLocal
    ):

        self.session_factory = session_factory

        self.db = None

    def __enter__(self):

        self.db = self.session_factory()

        self.projects = ProjectRepository(
            self.db
        )

        self.recordings = RecordingRepository(
            self.db
        )

        self.jobs = JobRepository(
            self.db
        )

        self.analyses = AnalysisRepository(
            self.db
        )

        self.stems = StemRepository(
            self.db
        )

        self.exports = ExportRepository(
            self.db
        )

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        try:

            if exc_type is None:

                try:

                    self.db.commit()

                except Exception:

                    self.db.rollback()

                    raise

            else:

                self.db.rollback()

        finally:

            self.db.close()

        return False
