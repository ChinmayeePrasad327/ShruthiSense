
from typing import Annotated

from fastapi import (
    APIRouter,
    File,
    Form,
    Query,
    UploadFile,
    status
)

from fastapi.responses import FileResponse

from app.schemas.common import (
    ApiResponse,
    PaginatedResponse
)

from app.schemas.recording import (
    RecordingMode,
    RecordingResponse
)

from app.services.recording_service import (
    RecordingService
)


router = APIRouter(
    tags=["Recordings"]
)


# =================================================
# UPLOAD RECORDING
# =================================================

@router.post(
    "/projects/{project_id}/recordings",
    response_model=ApiResponse[RecordingResponse],
    status_code=status.HTTP_201_CREATED
)
def upload_recording(
    project_id: str,
    file: Annotated[UploadFile, File()],
    recording_mode: Annotated[
        RecordingMode,
        Form()
    ] = "solo"
):

    service = RecordingService()

    try:

        recording = service.create_recording(
            project_id=project_id,
            file=file.file,
            original_filename=file.filename or "",
            recording_mode=recording_mode
        )

    finally:

        file.file.close()

    return ApiResponse(
        message="Recording uploaded successfully.",
        data=recording
    )


# =================================================
# LIST PROJECT RECORDINGS
# =================================================

@router.get(
    "/projects/{project_id}/recordings",
    response_model=ApiResponse[
        PaginatedResponse[RecordingResponse]
    ]
)
def list_recordings(
    project_id: str,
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

    service = RecordingService()

    result = service.list_recordings(
        project_id=project_id,
        offset=offset,
        limit=limit
    )

    return ApiResponse(
        message="Recordings retrieved successfully.",
        data=PaginatedResponse(**result)
    )


# =================================================
# GET RECORDING
# =================================================

@router.get(
    "/recordings/{recording_id}",
    response_model=ApiResponse[RecordingResponse]
)
def get_recording(
    recording_id: str
):

    service = RecordingService()

    recording = service.get_recording(
        recording_id
    )

    return ApiResponse(
        message="Recording retrieved successfully.",
        data=recording
    )


# =================================================
# DOWNLOAD ORIGINAL RECORDING
# =================================================

@router.get(
    "/recordings/{recording_id}/download",
    response_class=FileResponse
)
def download_recording(
    recording_id: str
):

    service = RecordingService()

    result = service.get_download(
        recording_id
    )

    return FileResponse(
        path=result["file_path"],
        filename=result["filename"],
        media_type="application/octet-stream"
    )
