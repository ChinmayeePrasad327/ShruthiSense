
from sqlalchemy import select, func

from app.repositories.base_repository import BaseRepository

from app.models.entities import (
    Analysis,
    AudioStem,
    StudioExport
)


# =============================================
# BASE RECORDING ASSET REPOSITORY
# =============================================

class RecordingAssetRepository(BaseRepository):

    # =========================================
    # LIST ASSETS BY RECORDING
    # =========================================

    def list_by_recording(
        self,
        recording_id: str,
        offset: int = 0,
        limit: int | None = None
    ):

        if offset < 0:

            raise ValueError(
                "Offset cannot be negative."
            )

        if limit is not None and not 1 <= limit <= 100:

            raise ValueError(
                "Limit must be between 1 and 100."
            )

        statement = (
            select(self.model)
            .where(
                self.model.recording_id == recording_id
            )
            .order_by(
                self.model.created_at.desc(),
                self.model.id.desc()
            )
            .offset(offset)
        )

        if limit is not None:

            statement = statement.limit(limit)

        return list(
            self.db.scalars(statement).all()
        )

    # =========================================
    # COUNT ASSETS BY RECORDING
    # =========================================

    def count_by_recording(
        self,
        recording_id: str
    ):

        statement = (
            select(func.count())
            .select_from(self.model)
            .where(
                self.model.recording_id == recording_id
            )
        )

        return self.db.scalar(statement) or 0


# =============================================
# ANALYSIS REPOSITORY
# =============================================

class AnalysisRepository(RecordingAssetRepository):

    def __init__(self, db):

        super().__init__(
            db=db,
            model=Analysis
        )


# =============================================
# AUDIO STEM REPOSITORY
# =============================================

class StemRepository(RecordingAssetRepository):

    def __init__(self, db):

        super().__init__(
            db=db,
            model=AudioStem
        )

    def get_by_separation(
        self,
        recording_id: str,
        separation_job_id: str
    ):

        statement = (
            select(AudioStem)
            .where(
                AudioStem.recording_id == recording_id,
                AudioStem.separation_job_id
                == separation_job_id
            )
            .order_by(
                AudioStem.created_at.desc(),
                AudioStem.id.desc()
            )
        )

        return list(
            self.db.scalars(statement).all()
        )


# =============================================
# STUDIO EXPORT REPOSITORY
# =============================================

class ExportRepository(RecordingAssetRepository):

    def __init__(self, db):

        super().__init__(
            db=db,
            model=StudioExport
        )
