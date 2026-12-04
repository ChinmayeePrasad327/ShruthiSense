
from fastapi import APIRouter

from app.api.routes.projects import (
    router as project_router
)

from app.api.routes.recordings import (
    router as recording_router
)

from app.api.routes.analysis import (
    router as analysis_router
)

from app.api.routes.jobs import (
    router as job_router
)


api_router = APIRouter()


@api_router.get("/")
def api_information():

    return {
        "application": "ShrutiSense",
        "api_version": "v1",
        "description": (
            "Carnatic Music Intelligence "
            "and Audio Analysis API"
        )
    }


api_router.include_router(project_router)

api_router.include_router(recording_router)

api_router.include_router(analysis_router)

api_router.include_router(job_router)
