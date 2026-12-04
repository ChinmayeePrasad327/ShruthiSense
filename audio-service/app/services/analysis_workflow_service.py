
import logging
import uuid

from app.db.unit_of_work import UnitOfWork

from app.schemas.analysis import (
    ConfirmTonicRequest,
    TonicConfirmationResponse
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

from app.services.processing_service import (
    ProcessingService
)

from app.services.recording_service import (
    RecordingService
)

from app.core.serialization import to_json_safe


logger = logging.getLogger(__name__)


class AnalysisWorkflowService:

    # =========================================
    # CONSTRUCTOR
    # =========================================

    def __init__(
        self,
        uow_factory=None,
        processing_service=None,
        recording_service=None,
        analysis_storage=None
    ):

        self.uow_factory = (
            uow_factory or UnitOfWork
        )

        self.processing_service = processing_service

        self.recording_service = (
            recording_service
            or RecordingService(
                uow_factory=self.uow_factory
            )
        )

        self.analysis_storage = analysis_storage

    # =========================================
    # LAZY PROCESSING ENGINE INITIALIZATION
    # =========================================

    def get_processing_service(self):

        if self.processing_service is None:

            self.processing_service = (
                ProcessingService()
            )

        return self.processing_service

    # =========================================
    # LAZY ANALYSIS STORAGE INITIALIZATION
    # =========================================

    def get_analysis_storage(self):

        if self.analysis_storage is None:

            self.analysis_storage = (
                AnalysisStorageService()
            )

        return self.analysis_storage

    # =========================================
    # PREPARE RECORDING
    # =========================================

    def prepare_recording(
        self,
        recording_id: str
    ):

        # Retrieve validated original audio path.

        download = (
            self.recording_service.get_download(
                recording_id
            )
        )

        original_path = str(
            download["file_path"]
        )

        # Create persistent processing job.

        with self.uow_factory() as uow:

            recording = (
                uow.recordings.require(
                    recording_id
                )
            )

            recording_mode = (
                recording.recording_mode
            )

            job = uow.jobs.create_job(
                recording_id=recording_id,
                job_type="analysis",
                parameters={
                    "recording_mode": recording_mode
                }
            )

            job_id = job.id

        try:

            # Mark processing as started.

            with self.uow_factory() as uow:

                uow.jobs.transition(
                    job_id=job_id,
                    new_status="running",
                    progress=5,
                    stage="audio_preparation"
                )

            # Execute the existing processing engine.
            # No database transaction remains open
            # during expensive audio processing.

            processing = (
                self.get_processing_service()
            )

            prepared = processing.prepare_analysis(
                file_path=original_path,
                recording_mode=recording_mode
            )

            prepared = to_json_safe(prepared)

            if (
                prepared.get("status")
                != "awaiting_tonic_confirmation"
            ):

                raise RuntimeError(
                    "Unexpected preparation status."
                )

            # Construct the public response separately
            # from the internal preparation state.

            public_data = {
                "tonic_candidates": (
                    prepared["tonic_candidates"]
                ),
                "separation_applied": (
                    prepared["separation_applied"]
                ),
                "audio": prepared["audio"],
                "preparation_seconds": (
                    prepared["preparation_seconds"]
                )
            }

            # Persist preparation state.

            with self.uow_factory() as uow:

                job = uow.jobs.transition(
                    job_id=job_id,
                    new_status=(
                        "awaiting_tonic_confirmation"
                    ),
                    progress=50,
                    stage="tonic_confirmation",
                    result=prepared
                )

                response = PreparationResponse(
                    job=JobResponse.model_validate(job),
                    **public_data
                )

            return response

        except Exception:

            logger.exception(
                "Recording preparation failed: %s",
                recording_id
            )

            self.mark_job_failed(job_id)

            raise

    # =========================================
    # RETRIEVE PROCESSING JOB
    # =========================================

    def get_job(
        self,
        job_id: str
    ):

        with self.uow_factory() as uow:

            job = uow.jobs.require(job_id)

            return JobResponse.model_validate(job)

    # =========================================
    # PREPARATION FAILURE HANDLING
    # =========================================

    def mark_job_failed(
        self,
        job_id: str
    ):

        try:

            with self.uow_factory() as uow:

                job = uow.jobs.require(job_id)

                if job.status in (
                    "running",
                    "awaiting_tonic_confirmation"
                ):

                    uow.jobs.transition(
                        job_id=job_id,
                        new_status="failed",
                        progress=job.progress,
                        stage="failed",
                        error_message=(
                            "Audio preparation failed."
                        )
                    )

        except Exception:

            logger.exception(
                "Unable to persist job failure: %s",
                job_id
            )

    # =========================================
    # CONFIRM TONIC AND EXECUTE ANALYSIS
    # =========================================

    def confirm_tonic(
        self,
        job_id: str,
        request: ConfirmTonicRequest
    ):

        analysis_id = uuid.uuid4().hex

        result_saved = False

        # =====================================
        # STEP 1: VALIDATE AND CLAIM JOB
        # =====================================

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

            prepared = dict(job.result)

            if (
                prepared.get("status")
                != "awaiting_tonic_confirmation"
            ):

                raise JobConflictError(
                    "Invalid preparation state."
                )

            recording_id = job.recording_id

            uow.jobs.transition(
                job_id=job_id,
                new_status="running",
                progress=max(55, job.progress),
                stage="musical_analysis"
            )

        try:

            # =================================
            # STEP 2: EXECUTE MUSICAL ANALYSIS
            # =================================

            processing = (
                self.get_processing_service()
            )

            completed = processing.complete_analysis(
                prepared=prepared,
                tonic_frequency=(
                    request.tonic_frequency
                ),
                target_raga=request.target_raga,
                top_k=request.top_k,
                include_contour=(
                    request.include_contour
                )
            )

            completed = to_json_safe(completed)

            if completed.get("status") != "completed":

                raise RuntimeError(
                    "Unexpected analysis completion status."
                )

            analysis = completed["analysis"]

            if not isinstance(analysis, dict):

                raise RuntimeError(
                    "Invalid musical analysis result."
                )

            # =================================
            # STEP 3: BUILD ANALYSIS SUMMARY
            # =================================

            summary = self.build_analysis_summary(
                analysis
            )

            # =================================
            # STEP 4: SAVE COMPLETE JSON RESULT
            # =================================

            storage = self.get_analysis_storage()

            stored = storage.save_result(
                analysis_id=analysis_id,
                result=analysis
            )

            result_saved = True

            # =================================
            # STEP 5: PERSIST ANALYSIS METADATA
            # =================================

            # Analysis creation and job completion
            # occur within the same transaction.

            with self.uow_factory() as uow:

                uow.analyses.create(
                    id=analysis_id,
                    recording_id=recording_id,
                    preparation_id=prepared.get(
                        "preparation_id"
                    ),
                    tonic_frequency=(
                        request.tonic_frequency
                    ),
                    tonic_method="user_confirmed",
                    target_raga=request.target_raga,
                    predicted_raga=summary.get(
                        "predicted_raga"
                    ),
                    prediction_score=summary.get(
                        "prediction_score"
                    ),
                    separation_applied=bool(
                        prepared.get(
                            "separation_applied",
                            False
                        )
                    ),
                    result_path=stored["file_path"],
                    summary=summary
                )

                # =============================
                # STEP 6: COMPLETE JOB
                # =============================

                uow.jobs.transition(
                    job_id=job_id,
                    new_status="completed",
                    progress=100,
                    stage="completed",
                    result={
                        "analysis_id": analysis_id,
                        "preparation_id": prepared.get(
                            "preparation_id"
                        ),
                        "tonic_frequency": (
                            request.tonic_frequency
                        )
                    }
                )

                response = TonicConfirmationResponse(
                    job_id=job_id,
                    recording_id=recording_id,
                    analysis_id=analysis_id,
                    status="completed",
                    tonic_frequency=(
                        request.tonic_frequency
                    ),
                    target_raga=request.target_raga
                )

            return response

        except Exception:

            logger.exception(
                "Musical analysis failed: %s",
                job_id
            )

            # =================================
            # COMPENSATING FILESYSTEM OPERATION
            # =================================

            if result_saved:

                try:

                    self.get_analysis_storage().delete_result(
                        analysis_id
                    )

                except Exception:

                    logger.exception(
                        "Unable to clean analysis result: %s",
                        analysis_id
                    )

            self.mark_analysis_failed(job_id)

            raise

    # =========================================
    # BUILD COMPACT ANALYSIS SUMMARY
    # =========================================

    def build_analysis_summary(
        self,
        analysis: dict
    ):

        raga_analysis = (
            analysis.get("raga_analysis") or {}
        )

        statistical = (
            raga_analysis.get("statistical") or {}
        )

        predictions = (
            statistical.get("predictions") or []
        )

        top_prediction = (
            predictions[0]
            if predictions
            else {}
        )

        pitch = analysis.get("pitch") or {}

        evidence = (
            raga_analysis.get("evidence") or {}
        )

        return {
            "predicted_raga": (
                top_prediction.get("raga")
            ),
            "prediction_score": (
                top_prediction.get("score")
            ),
            "voiced_percentage": (
                pitch.get("voiced_percentage")
            ),
            "total_frames": (
                pitch.get("total_frames")
            ),
            "voiced_frames": (
                pitch.get("voiced_frames")
            ),
            "evidence_status": (
                evidence.get("status")
            )
        }

    # =========================================
    # MUSICAL ANALYSIS FAILURE HANDLING
    # =========================================

    def mark_analysis_failed(
        self,
        job_id: str
    ):

        try:

            with self.uow_factory() as uow:

                job = uow.jobs.require(job_id)

                if job.status == "running":

                    uow.jobs.transition(
                        job_id=job_id,
                        new_status="failed",
                        progress=job.progress,
                        stage="failed",
                        error_message=(
                            "Musical analysis failed."
                        )
                    )

        except Exception:

            logger.exception(
                "Unable to persist analysis failure: %s",
                job_id
            )
