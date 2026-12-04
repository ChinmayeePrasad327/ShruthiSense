
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import (
    Analysis,
    AudioStem,
    StudioExport
)

from app.repositories.base_repository import (
    BaseRepository
)


class RecordingAssetRepository(
    BaseRepository
):

    def list_by_recording(
        self,
        recording_id: str
    ):

        statement = (
            select(self.model)
            .where(
                self.model.recording_id
                == recording_id
            )
            .order_by(
                self.model.created_at.desc(),
                self.model.id.desc()
            )
        )

        return list(
            self.db.scalars(statement).all()
        )


class AnalysisRepository(
    RecordingAssetRepository
):

    def __init__(self, db: Session):

        super().__init__(db, Analysis)


class StemRepository(
    RecordingAssetRepository
):

    def __init__(self, db: Session):

        super().__init__(db, AudioStem)

    def get_by_separation(
        self,
        recording_id: str,
        separation_job_id: str
    ):

        statement = (
            select(AudioStem)
            .where(
                AudioStem.recording_id
                == recording_id,

                AudioStem.separation_job_id
                == separation_job_id
            )
        )

        return list(
            self.db.scalars(statement).all()
        )


class ExportRepository(
    RecordingAssetRepository
):

    def __init__(self, db: Session):

        super().__init__(db, StudioExport)
