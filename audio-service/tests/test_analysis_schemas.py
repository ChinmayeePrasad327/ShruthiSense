
from datetime import datetime, timezone

from pydantic import ValidationError

from app.schemas.analysis import (
    PrepareAnalysisRequest,
    ConfirmTonicRequest,
    AnalysisResponse
)

from app.schemas.job import JobResponse


def main():

    passed = 0

    def success(message):

        nonlocal passed

        passed += 1

        print(f"PASS: {message}")

    def expect_invalid(schema, payload):

        try:

            schema.model_validate(payload)

        except ValidationError:

            return

        raise AssertionError(
            "Expected validation failure"
        )

    # TEST 1: Preparation request

    PrepareAnalysisRequest()

    success("Valid preparation request")

    # TEST 2: Reject unexpected fields

    expect_invalid(
        PrepareAnalysisRequest,
        {"file_path": "unauthorized.wav"}
    )

    success("Internal file path rejected")

    # TEST 3: Valid tonic confirmation

    request = ConfirmTonicRequest(
        tonic_frequency=196.0
    )

    assert request.tonic_frequency == 196.0

    success("Valid tonic confirmation")

    # TEST 4: Default analysis parameters

    assert request.top_k == 5

    assert request.include_contour is True

    assert request.target_raga is None

    success("Default analysis parameters")

    # TEST 5: Target raga normalization

    request = ConfirmTonicRequest(
        tonic_frequency=196.0,
        target_raga="  Mohanam  "
    )

    assert request.target_raga == "Mohanam"

    success("Target raga normalization")

    # TEST 6: Invalid tonic range

    for frequency in [0, -196, 20, 2000]:

        expect_invalid(
            ConfirmTonicRequest,
            {"tonic_frequency": frequency}
        )

    success("Invalid tonic range rejected")

    # TEST 7: Non-finite frequencies

    for frequency in [
        float("nan"),
        float("inf"),
        float("-inf")
    ]:

        expect_invalid(
            ConfirmTonicRequest,
            {"tonic_frequency": frequency}
        )

    success("Non-finite tonic rejected")

    # TEST 8: Invalid prediction count

    for top_k in [0, -1, 11]:

        expect_invalid(
            ConfirmTonicRequest,
            {
                "tonic_frequency": 196,
                "top_k": top_k
            }
        )

    success("Invalid top-k rejected")

    # TEST 9: Empty target raga

    expect_invalid(
        ConfirmTonicRequest,
        {
            "tonic_frequency": 196,
            "target_raga": "   "
        }
    )

    success("Empty target raga rejected")

    # TEST 10: Unexpected confirmation fields

    expect_invalid(
        ConfirmTonicRequest,
        {
            "tonic_frequency": 196,
            "analysis_path": "internal.wav"
        }
    )

    success("Unexpected analysis path rejected")

    # TEST 11: Valid processing job

    job_data = {
        "id": "test-job",
        "recording_id": "test-recording",
        "job_type": "analysis",
        "status": "awaiting_tonic_confirmation",
        "progress": 50,
        "current_stage": "tonic_confirmation",
        "created_at": datetime.now(timezone.utc)
    }

    job = JobResponse.model_validate(job_data)

    assert job.progress == 50

    assert (
        job.status
        == "awaiting_tonic_confirmation"
    )

    success("Valid processing job response")

    # TEST 12: Invalid job status

    expect_invalid(
        JobResponse,
        {
            **job_data,
            "status": "unknown"
        }
    )

    success("Invalid job status rejected")

    # TEST 13: Invalid job progress

    for progress in [-1, 101, float("nan")]:

        expect_invalid(
            JobResponse,
            {
                **job_data,
                "progress": progress
            }
        )

    success("Invalid job progress rejected")

    # TEST 14: Internal job fields hidden

    job = JobResponse.model_validate({
        **job_data,
        "parameters": {
            "original_path": "internal.wav"
        },
        "result": {
            "analysis_path": "internal.wav"
        }
    })

    serialized = job.model_dump()

    assert "parameters" not in serialized

    assert "result" not in serialized

    success("Internal job fields hidden")

    # TEST 15: Analysis metadata response

    analysis = AnalysisResponse.model_validate({
        "id": "test-analysis",
        "recording_id": "test-recording",
        "tonic_frequency": 196,
        "tonic_method": "user_confirmed",
        "predicted_raga": "Mohanam",
        "prediction_score": 0.85,
        "separation_applied": False,
        "summary": {
            "voiced_percentage": 95
        },
        "created_at": datetime.now(timezone.utc),
        "result_path": "internal/result.json"
    })

    assert analysis.predicted_raga == "Mohanam"

    assert (
        "result_path"
        not in analysis.model_dump()
    )

    success("Analysis metadata and path protection")

    print("\n" + "=" * 50)

    print(
        f"Analysis schema tests passed: {passed}/15"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
