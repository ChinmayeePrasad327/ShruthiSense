
import io
import tempfile

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.unit_of_work import UnitOfWork

import app.models

from app.services.storage_service import StorageService
from app.services.recording_service import RecordingService

from app.services.analysis_workflow_service import (
    AnalysisWorkflowService
)


def generate_audio():

    sample_rate = 22050

    timestamps = (
        np.arange(sample_rate * 2)
        / sample_rate
    )

    waveform = (
        0.3 * np.sin(
            2 * np.pi * 196 * timestamps
        )
    )

    buffer = io.BytesIO()

    sf.write(
        buffer,
        waveform,
        sample_rate,
        format="WAV",
        subtype="PCM_16"
    )

    return buffer.getvalue()


def main():

    passed = 0

    def success(message):

        nonlocal passed

        passed += 1

        print(f"PASS: {message}")

    # =========================================
    # ISOLATED DATABASE
    # =========================================

    engine = create_engine(
        "sqlite://",
        connect_args={
            "check_same_thread": False
        },
        poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(
        dbapi_connection,
        connection_record
    ):

        cursor = dbapi_connection.cursor()

        cursor.execute(
            "PRAGMA foreign_keys=ON"
        )

        cursor.close()

    Base.metadata.create_all(engine)

    TestSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False
    )

    def uow_factory():

        return UnitOfWork(
            session_factory=TestSession
        )

    try:

        with tempfile.TemporaryDirectory() as temp:

            storage = StorageService(
                upload_dir=Path(temp) / "uploads",
                max_upload_size=1024 * 1024
            )

            recording_service = RecordingService(
                storage_service=storage,
                uow_factory=uow_factory
            )

            # Mock the expensive processing engine.

            processing_service = Mock()

            workflow = AnalysisWorkflowService(
                uow_factory=uow_factory,
                processing_service=processing_service,
                recording_service=recording_service
            )

            # Create test project.

            with uow_factory() as uow:

                project = (
                    uow.projects.create_project(
                        name="Analysis Workflow Test"
                    )
                )

                project_id = project.id

            audio_bytes = generate_audio()

            def create_recording(mode="solo"):

                return (
                    recording_service.create_recording(
                        project_id=project_id,
                        file=io.BytesIO(audio_bytes),
                        original_filename="test.wav",
                        recording_mode=mode
                    )
                )

            recording = create_recording()

            original_path = str(
                storage.get_file_path(recording.id)
            )

            # =================================
            # SIMULATED PREPARATION RESULT
            # =================================

            prepared = {
                "status": (
                    "awaiting_tonic_confirmation"
                ),
                "preparation_id": "test-preparation",
                "recording_mode": "solo",
                "original_path": original_path,
                "analysis_path": original_path,
                "separation_applied": False,
                "separation": None,
                "tonic_candidates": {
                    "status": "success",
                    "method": (
                        "pitch_class_relationship_heuristic"
                    ),
                    "valid_frames": 150,
                    "candidates": [
                        {
                            "pitch_class_cents": 1000,
                            "frequency_options": [
                                196.0,
                                392.0
                            ],
                            "score": 0.95,
                            "sa_prominence": 1.0,
                            "pa_prominence": 0.8,
                            "pitch_alignment": 1.0
                        }
                    ],
                    "score_margin": None
                },
                "audio": {
                    "duration": 2.0,
                    "sample_rate": 22050
                },
                "preparation_seconds": 0.5
            }

            processing_service.prepare_analysis.return_value = (
                prepared
            )

            # =================================
            # TEST 1: SUCCESSFUL PREPARATION
            # =================================

            response = workflow.prepare_recording(
                recording.id
            )

            job_id = response.job.id

            assert response.job.recording_id == recording.id

            assert response.job.job_type == "analysis"

            success("Successful recording preparation")

            # =================================
            # TEST 2: CORRECT JOB STATE
            # =================================

            assert (
                response.job.status
                == "awaiting_tonic_confirmation"
            )

            assert response.job.progress == 50

            assert (
                response.job.current_stage
                == "tonic_confirmation"
            )

            assert response.job.started_at is not None

            assert response.job.completed_at is None

            success("Correct preparation job state")

            # =================================
            # TEST 3: TONIC CANDIDATES
            # =================================

            candidates = (
                response.tonic_candidates["candidates"]
            )

            assert (
                candidates[0]["frequency_options"][0]
                == 196.0
            )

            assert candidates[0]["score"] == 0.95

            success("Tonic candidates returned correctly")

            # =================================
            # TEST 4: SOLO RECORDING MODE
            # =================================

            processing_service.prepare_analysis.assert_called_once_with(
                file_path=original_path,
                recording_mode="solo"
            )

            assert response.separation_applied is False

            success("Solo recording mode forwarded correctly")

            # =================================
            # TEST 5: DATABASE PERSISTENCE
            # =================================

            with uow_factory() as uow:

                saved_job = uow.jobs.require(job_id)

                assert (
                    saved_job.status
                    == "awaiting_tonic_confirmation"
                )

                assert saved_job.result is not None

                assert (
                    saved_job.result["preparation_id"]
                    == "test-preparation"
                )

                assert (
                    saved_job.result["analysis_path"]
                    == original_path
                )

            success("Preparation state persisted")

            # =================================
            # TEST 6: JOB RETRIEVAL
            # =================================

            retrieved = workflow.get_job(job_id)

            assert retrieved.id == job_id

            assert retrieved.progress == 50

            assert (
                retrieved.status
                == "awaiting_tonic_confirmation"
            )

            success("Persistent job retrieved")

            # =================================
            # TEST 7: INTERNAL PATH PROTECTION
            # =================================

            serialized = response.model_dump_json()

            assert "original_path" not in serialized

            assert "analysis_path" not in serialized

            assert "parameters" not in serialized

            assert "result" not in response.job.model_dump()

            success("Internal preparation fields hidden")

            # =================================
            # TEST 8: MISSING RECORDING
            # =================================

            processing_service.prepare_analysis.reset_mock()

            try:

                workflow.prepare_recording(
                    "nonexistent-recording"
                )

                raise AssertionError(
                    "Expected LookupError"
                )

            except LookupError:

                pass

            processing_service.prepare_analysis.assert_not_called()

            success("Missing recording rejected before processing")

            # =================================
            # TEST 9: MISSING JOB
            # =================================

            try:

                workflow.get_job(
                    "nonexistent-job"
                )

                raise AssertionError(
                    "Expected LookupError"
                )

            except LookupError:

                success("Missing job handled")

            # =================================
            # TEST 10: ACCOMPANIED RECORDING
            # =================================

            accompanied = create_recording(
                mode="accompanied"
            )

            accompanied_path = str(
                storage.get_file_path(accompanied.id)
            )

            processing_service.prepare_analysis.return_value = {
                **prepared,
                "recording_mode": "accompanied",
                "original_path": accompanied_path,
                "analysis_path": str(
                    Path(temp) / "vocals.wav"
                ),
                "separation_applied": True
            }

            accompanied_response = (
                workflow.prepare_recording(
                    accompanied.id
                )
            )

            processing_service.prepare_analysis.assert_called_once_with(
                file_path=accompanied_path,
                recording_mode="accompanied"
            )

            assert (
                accompanied_response.separation_applied
                is True
            )

            success("Accompanied recording mode handled")

            # =================================
            # TEST 11: PROCESSING FAILURE
            # =================================

            failed_recording = create_recording()

            processing_service.prepare_analysis.side_effect = (
                RuntimeError(
                    "Simulated pitch extraction failure"
                )
            )

            try:

                workflow.prepare_recording(
                    failed_recording.id
                )

                raise AssertionError(
                    "Expected processing failure"
                )

            except RuntimeError as exc:

                assert (
                    "Simulated pitch extraction failure"
                    in str(exc)
                )

            success("Processing failure propagated")

            # =================================
            # TEST 12: FAILED JOB PERSISTENCE
            # =================================

            with uow_factory() as uow:

                jobs = uow.jobs.list_by_recording(
                    failed_recording.id
                )

                assert len(jobs) == 1

                failed_job = jobs[0]

                assert failed_job.status == "failed"

                assert failed_job.completed_at is not None

                assert (
                    failed_job.error_message
                    == "Audio preparation failed."
                )

                assert failed_job.progress == 5

            success("Failed job state persisted")

            # =================================
            # TEST 13: ORIGINAL AUDIO PRESERVED
            # =================================

            failed_path = storage.get_file_path(
                failed_recording.id
            )

            assert failed_path.exists()

            assert (
                failed_path.read_bytes()
                == audio_bytes
            )

            success("Processing failure preserves original audio")

            # =================================
            # TEST 14: UNEXPECTED ENGINE STATUS
            # =================================

            processing_service.prepare_analysis.side_effect = None

            processing_service.prepare_analysis.return_value = {
                "status": "unexpected"
            }

            invalid_recording = create_recording()

            try:

                workflow.prepare_recording(
                    invalid_recording.id
                )

                raise AssertionError(
                    "Expected invalid preparation status"
                )

            except RuntimeError as exc:

                assert (
                    "Unexpected preparation status"
                    in str(exc)
                )

            with uow_factory() as uow:

                jobs = uow.jobs.list_by_recording(
                    invalid_recording.id
                )

                assert len(jobs) == 1

                assert jobs[0].status == "failed"

            success("Unexpected processing status rejected")

            # =================================
            # TEST 15: LAZY INITIALIZATION
            # =================================

            lazy_workflow = AnalysisWorkflowService(
                uow_factory=uow_factory,
                recording_service=recording_service
            )

            assert lazy_workflow.processing_service is None

            lazy_workflow.get_job(job_id)

            assert lazy_workflow.processing_service is None

            success("Job retrieval avoids ML initialization")

    finally:

        engine.dispose()

    print("\n" + "=" * 50)

    print(
        f"Analysis workflow tests passed: {passed}/15"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
