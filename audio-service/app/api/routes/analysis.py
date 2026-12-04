
from fastapi import APIRouter, Query

from app.schemas.common import (
    ApiResponse,
    PaginatedResponse
)

from app.schemas.analysis import (
    PrepareAnalysisRequest,
    AnalysisResponse,
    AnalysisDetailResponse
)

from app.schemas.job import (
    PreparationResponse
)

from app.services.analysis_workflow_service import (
    AnalysisWorkflowService
)

from app.services.analysis_query_service import (
    AnalysisQueryService
)


router = APIRouter(
    tags=["Musical Analysis"]
)


# =============================================
# PREPARE RECORDING
# =============================================

@router.post(
    "/recordings/{recording_id}/prepare",
    response_model=ApiResponse[
        PreparationResponse
    ],
    status_code=201
)
def prepare_recording(
    recording_id: str,
    payload: PrepareAnalysisRequest | None = None
):

    service = AnalysisWorkflowService()

    result = service.prepare_recording(
        recording_id=recording_id
    )

    return ApiResponse(
        message=(
            "Audio preparation completed. "
            "Please confirm the tonic frequency."
        ),
        data=result
    )


# =============================================
# RETRIEVE COMPLETE ANALYSIS
# =============================================

@router.get(
    "/analyses/{analysis_id}",
    response_model=ApiResponse[
        AnalysisDetailResponse
    ]
)
def get_analysis(
    analysis_id: str
):

    service = AnalysisQueryService()

    result = service.get_analysis(
        analysis_id=analysis_id
    )

    return ApiResponse(
        message=(
            "Musical analysis retrieved successfully."
        ),
        data=result
    )


# =============================================
# RETRIEVE RECORDING ANALYSIS HISTORY
# =============================================

@router.get(
    "/recordings/{recording_id}/analyses",
    response_model=ApiResponse[
        PaginatedResponse[AnalysisResponse]
    ]
)
def list_analyses(
    recording_id: str,
    offset: int = Query(
        default=0,
        ge=0
    ),
    limit: int = Query(
        default=20,
        ge=1,
        le=100
    )
):

    service = AnalysisQueryService()

    result = service.list_analyses(
        recording_id=recording_id,
        offset=offset,
        limit=limit
    )

    return ApiResponse(
        message=(
            "Analysis history retrieved successfully."
        ),
        data=PaginatedResponse[
            AnalysisResponse
        ](**result)
    )
