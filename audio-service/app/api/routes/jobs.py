
from fastapi import APIRouter

from app.schemas.common import ApiResponse

from app.schemas.job import (
    JobResponse,
    PreparationResponse
)

from app.schemas.analysis import (
    ConfirmTonicRequest,
    TonicConfirmationResponse
)

from app.services.analysis_workflow_service import (
    AnalysisWorkflowService
)

from app.services.analysis_query_service import (
    AnalysisQueryService
)


router = APIRouter(
    tags=["Processing Jobs"]
)


# =============================================
# RETRIEVE JOB
# =============================================

@router.get(
    "/jobs/{job_id}",
    response_model=ApiResponse[JobResponse]
)
def get_job(
    job_id: str
):

    service = AnalysisWorkflowService()

    job = service.get_job(job_id)

    return ApiResponse(
        message=(
            "Processing job retrieved successfully."
        ),
        data=job
    )


# =============================================
# RECOVER PREPARATION STATE
# =============================================

@router.get(
    "/jobs/{job_id}/preparation",
    response_model=ApiResponse[
        PreparationResponse
    ]
)
def get_preparation(
    job_id: str
):

    service = AnalysisQueryService()

    result = service.get_preparation(
        job_id=job_id
    )

    return ApiResponse(
        message=(
            "Preparation state retrieved successfully."
        ),
        data=result
    )


# =============================================
# CONFIRM TONIC AND EXECUTE ANALYSIS
# =============================================

@router.post(
    "/jobs/{job_id}/confirm-tonic",
    response_model=ApiResponse[
        TonicConfirmationResponse
    ]
)
def confirm_tonic(
    job_id: str,
    payload: ConfirmTonicRequest
):

    service = AnalysisWorkflowService()

    result = service.confirm_tonic(
        job_id=job_id,
        request=payload
    )

    return ApiResponse(
        message=(
            "Musical analysis completed successfully."
        ),
        data=result
    )
