
import unittest

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

from tests.test_analysis_completion import (
    TestAnalysisCompletion
)


class TestAnalysisAPI(unittest.TestCase):

    # =========================================
    # TEST ENVIRONMENT
    # =========================================

    def setUp(self):

        # Reuse the isolated service test setup.

        self.environment = TestAnalysisCompletion()

        self.addCleanup(
            self.environment.tearDown
        )

        self.environment.setUp()

        self.recording_id = (
            self.environment.recording_id
        )

        self.workflow = (
            self.environment.workflow
        )

        self.query = (
            self.environment.query
        )

        self.processing = (
            self.environment.processing
        )

        # Inject isolated services into API routes.

        targets = {
            "app.api.routes.analysis.AnalysisWorkflowService":
                self.workflow,

            "app.api.routes.analysis.AnalysisQueryService":
                self.query,

            "app.api.routes.jobs.AnalysisWorkflowService":
                self.workflow,

            "app.api.routes.jobs.AnalysisQueryService":
                self.query
        }

        for target, service in targets.items():

            patcher = patch(
                target,
                return_value=service
            )

            patcher.start()

            self.addCleanup(
                patcher.stop
            )

        self.client = TestClient(
            app,
            raise_server_exceptions=False
        )

        self.addCleanup(
            self.client.close
        )

        self.prefix = "/api/v1"

        self.confirmation_payload = {
            "tonic_frequency": 196.0,
            "target_raga": "Mohanam",
            "top_k": 5,
            "include_contour": True
        }

    # =========================================
    # HELPER METHODS
    # =========================================

    def prepare_recording(self):

        response = self.client.post(
            f"{self.prefix}/recordings/"
            f"{self.recording_id}/prepare",
            json={}
        )

        self.assertEqual(
            response.status_code,
            201,
            response.text
        )

        return response.json()["data"]

    def prepare_job(self):

        prepared = self.prepare_recording()

        return prepared["job"]["id"]

    def confirm_job(self, job_id):

        response = self.client.post(
            f"{self.prefix}/jobs/"
            f"{job_id}/confirm-tonic",
            json=self.confirmation_payload
        )

        self.assertEqual(
            response.status_code,
            200,
            response.text
        )

        return response.json()["data"]

    def complete_analysis(self):

        job_id = self.prepare_job()

        return self.confirm_job(job_id)

    # =========================================
    # 01. PREPARATION ENDPOINT
    # =========================================

    def test_prepare_recording(self):

        data = self.prepare_recording()

        self.assertEqual(
            data["job"]["status"],
            "awaiting_tonic_confirmation"
        )

        self.assertEqual(
            data["job"]["progress"],
            50
        )

        self.assertIn(
            "tonic_candidates",
            data
        )

    # =========================================
    # 02. MISSING RECORDING
    # =========================================

    def test_prepare_missing_recording(self):

        response = self.client.post(
            f"{self.prefix}/recordings/"
            "nonexistent/prepare",
            json={}
        )

        self.assertEqual(
            response.status_code,
            404
        )

        self.assertFalse(
            response.json()["success"]
        )

    # =========================================
    # 03. JOB STATUS
    # =========================================

    def test_get_job(self):

        job_id = self.prepare_job()

        response = self.client.get(
            f"{self.prefix}/jobs/{job_id}"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json()["data"]["id"],
            job_id
        )

    # =========================================
    # 04. MISSING JOB
    # =========================================

    def test_missing_job(self):

        response = self.client.get(
            f"{self.prefix}/jobs/nonexistent"
        )

        self.assertEqual(
            response.status_code,
            404
        )

    # =========================================
    # 05. PREPARATION RECOVERY
    # =========================================

    def test_preparation_recovery(self):

        job_id = self.prepare_job()

        response = self.client.get(
            f"{self.prefix}/jobs/"
            f"{job_id}/preparation"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertIn(
            "tonic_candidates",
            response.json()["data"]
        )

        self.processing.prepare_analysis.assert_called_once()

    # =========================================
    # 06. TONIC CONFIRMATION
    # =========================================

    def test_confirm_tonic(self):

        completed = self.complete_analysis()

        self.assertEqual(
            completed["status"],
            "completed"
        )

        self.assertEqual(
            completed["tonic_frequency"],
            196.0
        )

        self.assertIn(
            "analysis_id",
            completed
        )

    # =========================================
    # 07. INVALID TONIC FREQUENCY
    # =========================================

    def test_invalid_tonic_frequency(self):

        job_id = self.prepare_job()

        payload = {
            **self.confirmation_payload,
            "tonic_frequency": -196.0
        }

        response = self.client.post(
            f"{self.prefix}/jobs/"
            f"{job_id}/confirm-tonic",
            json=payload
        )

        self.assertEqual(
            response.status_code,
            422
        )

        self.processing.complete_analysis.assert_not_called()

    # =========================================
    # 08. INVALID TOP K
    # =========================================

    def test_invalid_top_k(self):

        job_id = self.prepare_job()

        payload = {
            **self.confirmation_payload,
            "top_k": 100
        }

        response = self.client.post(
            f"{self.prefix}/jobs/"
            f"{job_id}/confirm-tonic",
            json=payload
        )

        self.assertEqual(
            response.status_code,
            422
        )

    # =========================================
    # 09. UNKNOWN REQUEST FIELD
    # =========================================

    def test_unknown_request_field(self):

        job_id = self.prepare_job()

        payload = {
            **self.confirmation_payload,
            "unknown_field": "invalid"
        }

        response = self.client.post(
            f"{self.prefix}/jobs/"
            f"{job_id}/confirm-tonic",
            json=payload
        )

        self.assertEqual(
            response.status_code,
            422
        )

    # =========================================
    # 10. DUPLICATE CONFIRMATION
    # =========================================

    def test_duplicate_confirmation(self):

        job_id = self.prepare_job()

        self.confirm_job(job_id)

        response = self.client.post(
            f"{self.prefix}/jobs/"
            f"{job_id}/confirm-tonic",
            json=self.confirmation_payload
        )

        self.assertEqual(
            response.status_code,
            409
        )

        self.processing.complete_analysis.assert_called_once()

    # =========================================
    # 11. COMPLETED JOB STATUS
    # =========================================

    def test_completed_job_status(self):

        completed = self.complete_analysis()

        job_id = completed["job_id"]

        response = self.client.get(
            f"{self.prefix}/jobs/{job_id}"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        data = response.json()["data"]

        self.assertEqual(
            data["status"],
            "completed"
        )

        self.assertEqual(
            data["progress"],
            100
        )

    # =========================================
    # 12. COMPLETED PREPARATION PROTECTION
    # =========================================

    def test_completed_preparation(self):

        completed = self.complete_analysis()

        job_id = completed["job_id"]

        response = self.client.get(
            f"{self.prefix}/jobs/"
            f"{job_id}/preparation"
        )

        self.assertEqual(
            response.status_code,
            409
        )

    # =========================================
    # 13. COMPLETE ANALYSIS RETRIEVAL
    # =========================================

    def test_get_analysis(self):

        completed = self.complete_analysis()

        analysis_id = completed["analysis_id"]

        response = self.client.get(
            f"{self.prefix}/analyses/"
            f"{analysis_id}"
        )

        self.assertEqual(
            response.status_code,
            200,
            response.text
        )

        data = response.json()["data"]

        self.assertEqual(
            data["metadata"]["id"],
            analysis_id
        )

        self.assertIn(
            "raga_analysis",
            data["result"]
        )

        self.assertIn(
            "pitch_contour",
            data["result"]
        )

    # =========================================
    # 14. MISSING ANALYSIS
    # =========================================

    def test_missing_analysis(self):

        response = self.client.get(
            f"{self.prefix}/analyses/nonexistent"
        )

        self.assertEqual(
            response.status_code,
            404
        )

    # =========================================
    # 15. ANALYSIS HISTORY
    # =========================================

    def test_analysis_history(self):

        self.complete_analysis()

        self.complete_analysis()

        response = self.client.get(
            f"{self.prefix}/recordings/"
            f"{self.recording_id}/analyses"
        )

        self.assertEqual(
            response.status_code,
            200,
            response.text
        )

        data = response.json()["data"]

        self.assertEqual(
            data["total"],
            2
        )

        self.assertEqual(
            len(data["items"]),
            2
        )

    # =========================================
    # 16. PAGINATED HISTORY
    # =========================================

    def test_history_pagination(self):

        for _ in range(3):

            self.complete_analysis()

        response = self.client.get(
            f"{self.prefix}/recordings/"
            f"{self.recording_id}/analyses",
            params={
                "offset": 0,
                "limit": 2
            }
        )

        self.assertEqual(
            response.status_code,
            200
        )

        data = response.json()["data"]

        self.assertEqual(
            data["total"],
            3
        )

        self.assertEqual(
            len(data["items"]),
            2
        )

    # =========================================
    # 17. INVALID PAGINATION
    # =========================================

    def test_invalid_pagination(self):

        response = self.client.get(
            f"{self.prefix}/recordings/"
            f"{self.recording_id}/analyses",
            params={
                "offset": -1,
                "limit": 101
            }
        )

        self.assertEqual(
            response.status_code,
            422
        )

    # =========================================
    # 18. INTERNAL PATH PROTECTION
    # =========================================

    def test_internal_path_protection(self):

        completed = self.complete_analysis()

        analysis_id = completed["analysis_id"]

        response = self.client.get(
            f"{self.prefix}/analyses/"
            f"{analysis_id}"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        data = response.json()["data"]

        self.assertNotIn(
            "result_path",
            data["metadata"]
        )

        self.assertNotIn(
            "file_path",
            data["result"]["audio"]
        )

        self.assertNotIn(
            "internal_debug",
            data["result"]
        )

    # =========================================
    # 19. INTERNAL PROCESSING FAILURE
    # =========================================

    def test_processing_failure(self):

        job_id = self.prepare_job()

        self.processing.complete_analysis.side_effect = (
            RuntimeError(
                "Sensitive internal processing error"
            )
        )

        response = self.client.post(
            f"{self.prefix}/jobs/"
            f"{job_id}/confirm-tonic",
            json=self.confirmation_payload
        )

        self.assertEqual(
            response.status_code,
            500
        )

        data = response.json()

        self.assertFalse(
            data["success"]
        )

        self.assertEqual(
            data["error_code"],
            "INTERNAL_SERVER_ERROR"
        )

        self.assertNotIn(
            "Sensitive internal processing error",
            response.text
        )

        job_response = self.client.get(
            f"{self.prefix}/jobs/{job_id}"
        )

        self.assertEqual(
            job_response.status_code,
            200
        )

        self.assertEqual(
            job_response.json()["data"]["status"],
            "failed"
        )

    # =========================================
    # 20. COMPLETE HTTP WORKFLOW
    # =========================================

    def test_complete_http_workflow(self):

        prepared = self.prepare_recording()

        job_id = prepared["job"]["id"]

        completed = self.confirm_job(job_id)

        analysis_id = completed["analysis_id"]

        response = self.client.get(
            f"{self.prefix}/analyses/"
            f"{analysis_id}"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        data = response.json()["data"]

        self.assertEqual(
            data["metadata"]["recording_id"],
            self.recording_id
        )

        self.assertEqual(
            data["metadata"]["tonic_frequency"],
            196.0
        )

        self.assertEqual(
            data["metadata"]["target_raga"],
            "Mohanam"
        )

        self.assertEqual(
            data["metadata"]["predicted_raga"],
            "Mohanam"
        )

        self.processing.prepare_analysis.assert_called_once()

        self.processing.complete_analysis.assert_called_once()


if __name__ == "__main__":

    # Load only HTTP tests, not the imported
    # service-level TestCase.

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestAnalysisAPI
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    raise SystemExit(
        0 if result.wasSuccessful() else 1
    )
