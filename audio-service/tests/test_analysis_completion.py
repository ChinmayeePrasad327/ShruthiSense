
import io
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.unit_of_work import UnitOfWork

from app.schemas.analysis import ConfirmTonicRequest

from app.repositories.job_repository import (
    JobConflictError
)

from app.services.storage_service import (
    StorageService
)

from app.services.recording_service import (
    RecordingService
)

from app.services.analysis_storage_service import (
    AnalysisStorageService
)

from app.services.analysis_workflow_service import (
    AnalysisWorkflowService
)

from app.services.analysis_query_service import (
    AnalysisQueryService
)

import app.models


class TestAnalysisCompletion(unittest.TestCase):

    # =========================================
    # TEST ENVIRONMENT
    # =========================================

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.root = Path(self.temp.name)

        self.engine = create_engine(
            "sqlite://",
            connect_args={
                "check_same_thread": False
            },
            poolclass=StaticPool
        )

        @event.listens_for(
            self.engine,
            "connect"
        )
        def enable_foreign_keys(
            dbapi_connection,
            connection_record
        ):

            cursor = dbapi_connection.cursor()

            cursor.execute(
                "PRAGMA foreign_keys=ON"
            )

            cursor.close()

        Base.metadata.create_all(
            self.engine
        )

        self.Session = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False
        )

        self.uow_factory = lambda: UnitOfWork(
            session_factory=self.Session
        )

        self.storage = StorageService(
            upload_dir=self.root / "uploads",
            max_upload_size=1024 * 1024
        )

        self.analysis_storage = (
            AnalysisStorageService(
                storage_dir=self.root / "analyses"
            )
        )

        self.recording_service = RecordingService(
            storage_service=self.storage,
            uow_factory=self.uow_factory
        )

        self.processing = Mock()

        self.workflow = AnalysisWorkflowService(
            uow_factory=self.uow_factory,
            processing_service=self.processing,
            recording_service=self.recording_service,
            analysis_storage=self.analysis_storage
        )

        self.query = AnalysisQueryService(
            uow_factory=self.uow_factory,
            analysis_storage=self.analysis_storage
        )

        # Create project.

        with self.uow_factory() as uow:

            project = uow.projects.create_project(
                name="Integration Test Project"
            )

            self.project_id = project.id

        # Generate synthetic audio.

        sample_rate = 22050

        t = np.arange(
            sample_rate * 2
        ) / sample_rate

        waveform = (
            0.5 * np.sin(
                2 * np.pi * 196 * t
            )
        )

        audio = io.BytesIO()

        sf.write(
            audio,
            waveform,
            sample_rate,
            format="WAV",
            subtype="PCM_16"
        )

        audio.seek(0)

        recording = (
            self.recording_service.create_recording(
                project_id=self.project_id,
                file=audio,
                original_filename="test.wav",
                recording_mode="solo"
            )
        )

        self.recording_id = recording.id

        # Mock preparation output.

        self.processing.prepare_analysis.return_value = {
            "status": "awaiting_tonic_confirmation",
            "preparation_id": "a" * 32,
            "recording_mode": "solo",
            "original_path": str(
                self.root / "private.wav"
            ),
            "analysis_path": str(
                self.root / "private.wav"
            ),
            "separation_applied": False,
            "separation": None,
            "tonic_candidates": {
                "candidates": [
                    {
                        "frequency": 196.0,
                        "score": 0.9
                    }
                ]
            },
            "audio": {
                "duration": 2.0,
                "sample_rate": 22050
            },
            "preparation_seconds": 0.1
        }

        # Mock complete musical analysis.

        self.processing.complete_analysis.return_value = {
            "status": "completed",
            "analysis": {
                "status": "success",
                "mode": "practice",
                "audio": {
                    "duration": 2.0,
                    "sample_rate": 22050,
                    "file_path": "private/audio.wav"
                },
                "tonic": {
                    "frequency": 196.0,
                    "method": "manual"
                },
                "pitch": {
                    "total_frames": 170,
                    "voiced_frames": 160,
                    "voiced_percentage": 94.12
                },
                "raga_analysis": {
                    "statistical": {
                        "predictions": [
                            {
                                "raga": "Mohanam",
                                "score": 0.8
                            }
                        ]
                    },
                    "musical": {},
                    "evidence": {
                        "status": "agreement"
                    }
                },
                "swara_analysis": {},
                "practice_analysis": {
                    "similarity": 0.95
                },
                "movement_analysis": {},
                "pitch_contour": {
                    "timestamps": [
                        0.0, 0.01, 0.02
                    ],
                    "frequencies": [
                        196.0, 196.0, None
                    ]
                },
                "warnings": [],
                "timings": {},
                "internal_debug": {
                    "secret": "internal"
                }
            }
        }

        self.request = ConfirmTonicRequest(
            tonic_frequency=196.0,
            target_raga="Mohanam",
            top_k=5,
            include_contour=True
        )

    def tearDown(self):

        self.engine.dispose()

        self.temp.cleanup()

    # =========================================
    # HELPER METHODS
    # =========================================

    def prepare_job(self):

        prepared = self.workflow.prepare_recording(
            self.recording_id
        )

        return prepared.job.id

    def complete_job(self):

        job_id = self.prepare_job()

        return self.workflow.confirm_tonic(
            job_id=job_id,
            request=self.request
        )

    def get_analysis_count(self):

        with self.uow_factory() as uow:

            return uow.analyses.count_by_recording(
                self.recording_id
            )

    def get_result_files(self):

        return list(
            (self.root / "analyses").glob(
                "*.json"
            )
        )

    # =========================================
    # 01. SUCCESSFUL TONIC CONFIRMATION
    # =========================================

    def test_successful_confirmation(self):

        result = self.complete_job()

        self.assertEqual(
            result.status,
            "completed"
        )

        self.assertEqual(
            result.tonic_frequency,
            196.0
        )

        self.assertEqual(
            result.recording_id,
            self.recording_id
        )

        self.assertEqual(
            result.target_raga,
            "Mohanam"
        )

    # =========================================
    # 02. JOB COMPLETION
    # =========================================

    def test_job_completion(self):

        result = self.complete_job()

        job = self.workflow.get_job(
            result.job_id
        )

        self.assertEqual(
            job.status,
            "completed"
        )

        self.assertEqual(
            job.progress,
            100
        )

        self.assertIsNotNone(
            job.completed_at
        )

    # =========================================
    # 03. DATABASE PERSISTENCE
    # =========================================

    def test_database_persistence(self):

        result = self.complete_job()

        with self.uow_factory() as uow:

            analysis = uow.analyses.require(
                result.analysis_id
            )

            self.assertEqual(
                analysis.predicted_raga,
                "Mohanam"
            )

            self.assertAlmostEqual(
                analysis.prediction_score,
                0.8
            )

            self.assertEqual(
                analysis.tonic_method,
                "user_confirmed"
            )

    # =========================================
    # 04. JSON PERSISTENCE
    # =========================================

    def test_json_persistence(self):

        result = self.complete_job()

        stored = self.analysis_storage.load_result(
            result.analysis_id
        )

        self.assertIn(
            "pitch_contour",
            stored
        )

        self.assertIn(
            "raga_analysis",
            stored
        )

        self.assertEqual(
            len(self.get_result_files()),
            1
        )

    # =========================================
    # 05. PROCESSING PARAMETERS
    # =========================================

    def test_processing_parameters(self):

        self.complete_job()

        kwargs = (
            self.processing.complete_analysis
            .call_args.kwargs
        )

        self.assertEqual(
            kwargs["tonic_frequency"],
            196.0
        )

        self.assertEqual(
            kwargs["target_raga"],
            "Mohanam"
        )

        self.assertEqual(
            kwargs["top_k"],
            5
        )

        self.assertTrue(
            kwargs["include_contour"]
        )

    # =========================================
    # 06. DUPLICATE CONFIRMATION
    # =========================================

    def test_duplicate_confirmation(self):

        result = self.complete_job()

        with self.assertRaises(
            JobConflictError
        ):

            self.workflow.confirm_tonic(
                result.job_id,
                self.request
            )

        self.assertEqual(
            self.get_analysis_count(),
            1
        )

        self.processing.complete_analysis.assert_called_once()

        self.assertEqual(
            self.workflow.get_job(
                result.job_id
            ).status,
            "completed"
        )

    # =========================================
    # 07. MISSING JOB
    # =========================================

    def test_missing_job(self):

        with self.assertRaises(
            LookupError
        ):

            self.workflow.confirm_tonic(
                "nonexistent",
                self.request
            )

        self.processing.complete_analysis.assert_not_called()

    # =========================================
    # 08. PROCESSING FAILURE
    # =========================================

    def test_processing_failure(self):

        job_id = self.prepare_job()

        self.processing.complete_analysis.side_effect = (
            RuntimeError(
                "Simulated processing failure"
            )
        )

        with self.assertRaises(
            RuntimeError
        ):

            self.workflow.confirm_tonic(
                job_id,
                self.request
            )

        job = self.workflow.get_job(
            job_id
        )

        self.assertEqual(
            job.status,
            "failed"
        )

        self.assertEqual(
            self.get_analysis_count(),
            0
        )

        self.assertEqual(
            len(self.get_result_files()),
            0
        )

    # =========================================
    # 09. STORAGE FAILURE
    # =========================================

    def test_storage_failure(self):

        job_id = self.prepare_job()

        with patch.object(
            self.analysis_storage,
            "save_result",
            side_effect=OSError(
                "Simulated storage failure"
            )
        ):

            with self.assertRaises(OSError):

                self.workflow.confirm_tonic(
                    job_id,
                    self.request
                )

        self.assertEqual(
            self.workflow.get_job(job_id).status,
            "failed"
        )

        self.assertEqual(
            self.get_analysis_count(),
            0
        )

    # =========================================
    # 10. DATABASE FAILURE AND FILE CLEANUP
    # =========================================

    def test_database_failure_cleanup(self):

        job_id = self.prepare_job()

        from app.repositories.asset_repository import (
            AnalysisRepository
        )

        with patch.object(
            AnalysisRepository,
            "create",
            side_effect=RuntimeError(
                "Simulated database failure"
            )
        ):

            with self.assertRaises(RuntimeError):

                self.workflow.confirm_tonic(
                    job_id,
                    self.request
                )

        self.assertEqual(
            self.get_analysis_count(),
            0
        )

        self.assertEqual(
            len(self.get_result_files()),
            0
        )

        self.assertEqual(
            self.workflow.get_job(job_id).status,
            "failed"
        )

    # =========================================
    # 11. ANALYSIS RETRIEVAL
    # =========================================

    def test_analysis_retrieval(self):

        completed = self.complete_job()

        result = self.query.get_analysis(
            completed.analysis_id
        )

        self.assertEqual(
            result.metadata.id,
            completed.analysis_id
        )

        self.assertIn(
            "pitch_contour",
            result.result
        )

    # =========================================
    # 12. INTERNAL PATH HIDING
    # =========================================

    def test_internal_path_hiding(self):

        completed = self.complete_job()

        result = self.query.get_analysis(
            completed.analysis_id
        )

        payload = result.model_dump()

        self.assertNotIn(
            "result_path",
            payload["metadata"]
        )

        self.assertNotIn(
            "file_path",
            payload["result"]["audio"]
        )

        self.assertNotIn(
            "internal_debug",
            payload["result"]
        )

    # =========================================
    # 13. ANALYSIS HISTORY
    # =========================================

    def test_analysis_history(self):

        self.complete_job()

        self.complete_job()

        history = self.query.list_analyses(
            self.recording_id
        )

        self.assertEqual(
            history["total"],
            2
        )

        self.assertEqual(
            len(history["items"]),
            2
        )

    # =========================================
    # 14. HISTORY PAGINATION
    # =========================================

    def test_history_pagination(self):

        self.complete_job()

        self.complete_job()

        self.complete_job()

        page_one = self.query.list_analyses(
            self.recording_id,
            offset=0,
            limit=2
        )

        page_two = self.query.list_analyses(
            self.recording_id,
            offset=2,
            limit=2
        )

        self.assertEqual(
            page_one["total"],
            3
        )

        self.assertEqual(
            len(page_one["items"]),
            2
        )

        self.assertEqual(
            len(page_two["items"]),
            1
        )

        first_ids = {
            item.id
            for item in page_one["items"]
        }

        second_ids = {
            item.id
            for item in page_two["items"]
        }

        self.assertTrue(
            first_ids.isdisjoint(second_ids)
        )

    # =========================================
    # 15. PREPARATION RECOVERY
    # =========================================

    def test_preparation_recovery(self):

        job_id = self.prepare_job()

        recovered = self.query.get_preparation(
            job_id
        )

        self.assertEqual(
            recovered.job.status,
            "awaiting_tonic_confirmation"
        )

        self.assertEqual(
            recovered.job.id,
            job_id
        )

        self.processing.prepare_analysis.assert_called_once()

    # =========================================
    # 16. COMPLETED PREPARATION PROTECTION
    # =========================================

    def test_completed_preparation_protection(self):

        completed = self.complete_job()

        with self.assertRaises(
            JobConflictError
        ):

            self.query.get_preparation(
                completed.job_id
            )

    # =========================================
    # 17. MISSING ANALYSIS
    # =========================================

    def test_missing_analysis(self):

        with self.assertRaises(
            LookupError
        ):

            self.query.get_analysis(
                "nonexistent"
            )

    # =========================================
    # 18. MISSING RESULT FILE
    # =========================================

    def test_missing_result_file(self):

        completed = self.complete_job()

        self.analysis_storage.delete_result(
            completed.analysis_id
        )

        with self.assertRaises(
            LookupError
        ):

            self.query.get_analysis(
                completed.analysis_id
            )

    # =========================================
    # 19. EMPTY ANALYSIS HISTORY
    # =========================================

    def test_empty_analysis_history(self):

        history = self.query.list_analyses(
            self.recording_id
        )

        self.assertEqual(
            history["total"],
            0
        )

        self.assertEqual(
            history["items"],
            []
        )

    # =========================================
    # 20. INVALID PAGINATION
    # =========================================

    def test_invalid_pagination(self):

        with self.assertRaises(ValueError):

            self.query.list_analyses(
                self.recording_id,
                offset=-1
            )

        with self.assertRaises(ValueError):

            self.query.list_analyses(
                self.recording_id,
                limit=101
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
