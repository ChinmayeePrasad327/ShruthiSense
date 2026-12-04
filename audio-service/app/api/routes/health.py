
from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.db.session import SessionLocal
from app.schemas.common import HealthResponse


router = APIRouter(
    tags=["Health"]
)


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    database_status = "connected"

    try:

        with SessionLocal() as db:

            db.execute(
                text("SELECT 1")
            )

    except SQLAlchemyError:

        database_status = "unavailable"

    healthy = (
        database_status == "connected"
    )

    result = HealthResponse(

        status=(
            "healthy"
            if healthy
            else "degraded"
        ),

        application=settings.app_name,

        version=settings.app_version,

        environment=settings.environment,

        database=database_status,

        timestamp=datetime.now(
            timezone.utc
        )
    )

    if not healthy:

        return JSONResponse(
            status_code=503,
            content=result.model_dump(
                mode="json"
            )
        )

    return result
