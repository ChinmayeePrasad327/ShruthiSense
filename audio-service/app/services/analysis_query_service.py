
from pathlib import Path



from app.db.unit_of_work import UnitOfWork



from app.schemas.analysis import (
    AnalysisResponse,
    AnalysisDetailResponse
)

from app.schemas.job import (
    JobResponse,
    PreparationResponse
)

from app.repositories.job_repository import (
    JobConflictError
)

from app.services.analysis_storage_service import (
    AnalysisStorageService
)


class AnalysisQueryService:

    # Public musical result sections.

    PUBLIC_ANALYSIS_FIELDS = {
        "status",
        "mode",
        "audio",
        "tonic",
        "pitch",
        "raga_analysis",
        "swara_analysis",
        "practice_analysis",
        "movement_analysis",
        "warnings",
        "pitch_contour",
        "timings"
    }

    # Internal filesystem fields.

    PRIVATE_FIELDS = {
        "path",
        "file_path",
        "original_path",
        "analysis_path",
        "result_path",
        "model_path",
        "output_path",
        "input_path",
        "storage_dir",
        "job_dir",
        "directory",
        "log_path"
    }

    def __init__(
        self,
        uow_factory=None,
        analysis_storage=None
    ):

        self.uow_factory = (
            uow_factory or UnitOfWork
        )

        self.analysis_storage = (
            analysis_storage
        )

    # =========================================
    # LAZY STORAGE INITIALIZATION
    # =========================================

    def get_analysis_storage(self):

        if self.analysis_storage is None:

            self.analysis_storage = (
                AnalysisStorageService()
            )

        return self.analysis_storage

    # =========================================
    # REMOVE INTERNAL FIELDS
    # =========================================

    def sanitize_result(self, value):

        if isinstance(value, dict):

            return {
                key: self.sanitize_result(item)
                for key, item in value.items()
                if key.lower() not in self.PRIVATE_FIELDS
                and not key.lower().endswith("_path")
                and not key.lower().endswith("_dir")
            }

        if isinstance(value, list):

            return [
                self.sanitize_result(item)
                for item in value
            ]

        return value

    # =========================================
    # RETRIEVE COMPLETE ANALYSIS
    # =========================================

    def get_analysis(
        self,
        analysis_id: str
    ):

        # Retrieve database metadata.

        with self.uow_factory() as uow:

            analysis = uow.analyses.require(
                analysis_id
            )

            metadata = (
                AnalysisResponse.model_validate(
                    analysis
                )
            )

            expected_path = Path(
                analysis.result_path
            ).resolve()

        # Validate the stored file location.

        storage = self.get_analysis_storage()

        actual_path = storage.resolve_path(
            analysis_id
        ).resolve()

        if actual_path != expected_path:

            raise RuntimeError(
                "Analysis storage path mismatch."
            )

        # Load complete analytical payload.

        result = storage.load_result(
            analysis_id
        )

        # Select public result sections.

        public_result = {
            key: value
            for key, value in result.items()
            if key in self.PUBLIC_ANALYSIS_FIELDS
        }

        public_result = self.sanitize_result(
            public_result
        )

        metadata = metadata.model_copy(
            update={
                "summary": self.sanitize_result(
                    metadata.summary
                )
            }
        )

        return AnalysisDetailResponse(
            metadata=metadata,
            result=public_result
        )

    # =========================================
    # LIST ANALYSIS HISTORY
    # =========================================

    def list_analyses(
        self,
        recording_id: str,
        offset: int = 0,
        limit: int = 20
    ):

        if offset < 0:

            raise ValueError(
                "Offset cannot be negative."
            )

        if not 1 <= limit <= 100:

            raise ValueError(
                "Limit must be between 1 and 100."
            )

        with self.uow_factory() as uow:

            # Ensure recording exists.

            uow.recordings.require(
                recording_id
            )

            # Retrieve paginated analyses.

            analyses = (
                uow.analyses.list_by_recording(
                    recording_id=recording_id,
                    offset=offset,
                    limit=limit
                )
            )

            # Count all matching analyses.

            total = (
                uow.analyses.count_by_recording(
                    recording_id
                )
            )

            items = []

            for analysis in analyses:

                metadata = (
                    AnalysisResponse.model_validate(
                        analysis
                    )
                )

                metadata = metadata.model_copy(
                    update={
                        "summary": self.sanitize_result(
                            metadata.summary
                        )
                    }
                )

                items.append(metadata)

        return {
            "items": items,
            "total": total,
            "offset": offset,
            "limit": limit
        }

    # =========================================
    # RECOVER TONIC PREPARATION
    # =========================================

    def get_preparation(
        self,
        job_id: str
    ):

        with self.uow_factory() as uow:

            job = uow.jobs.require(job_id)

            if job.job_type != "analysis":

                raise JobConflictError(
                    "Job is not an analysis job."
                )

            if (
                job.status
                != "awaiting_tonic_confirmation"
            ):

                raise JobConflictError(
                    "Job is not awaiting tonic confirmation."
                )

            if not isinstance(job.result, dict):

                raise JobConflictError(
                    "Preparation state is unavailable."
                )

            prepared = job.result

            if (
                prepared.get("status")
                != "awaiting_tonic_confirmation"
            ):

                raise JobConflictError(
                    "Invalid preparation state."
                )

            return PreparationResponse(
                job=JobResponse.model_validate(job),
                tonic_candidates=self.sanitize_result(
                    prepared["tonic_candidates"]
                ),
                separation_applied=(
                    prepared["separation_applied"]
                ),
                audio=self.sanitize_result(
                    prepared["audio"]
                ),
                preparation_seconds=(
                    prepared["preparation_seconds"]
                )
            )
