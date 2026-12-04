from fastapi import APIRouter

from app.api.routes.projects import (
    router as project_router
)

from app.api.routes.recordings import (
    router as recording_router
)


api_router = APIRouter()


@api_router.get(
    "/",
    tags=["General"]
)
def api_information():

    return {
        "application": "ShrutiSense",
        "api_version": "v1",
        "description": (
            "Carnatic music intelligence "
            "and audio processing API"
        )
    }


api_router.include_router(project_router)

api_router.include_router(recording_router)