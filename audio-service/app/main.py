
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings

from app.db.base import Base
from app.db.session import engine

from app.api.router import api_router

from app.api.routes.health import (
    router as health_router
)

from app.api.exceptions import (
    register_exception_handlers
)

# Register SQLAlchemy entities.
import app.models


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    )
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Starting ShrutiSense API"
    )

    settings.storage_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    settings.uploads_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    settings.analyses_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    Base.metadata.create_all(
        bind=engine
    )

    logger.info(
        "Application initialization completed"
    )

    yield

    engine.dispose()

    logger.info(
        "ShrutiSense API stopped"
    )


app = FastAPI(

    title=settings.app_name,

    version=settings.app_version,

    description=(
        "Carnatic music intelligence platform "
        "for tonic estimation, raga recognition, "
        "swara analysis, melodic movement analysis, "
        "source separation and audio transformation."
    ),

    debug=settings.debug,

    lifespan=lifespan
)


app.add_middleware(

    CORSMiddleware,

    allow_origins=settings.cors_origins,

    allow_credentials=False,

    allow_methods=[
        "GET",
        "POST",
        "PATCH",
        "DELETE",
        "OPTIONS"
    ],

    allow_headers=["*"]
)


register_exception_handlers(app)


app.include_router(
    health_router
)


app.include_router(
    api_router,
    prefix=settings.api_prefix
)


@app.get(
    "/",
    tags=["General"]
)
def root():

    return {

        "application": settings.app_name,

        "version": settings.app_version,

        "status": "running",

        "documentation": "/docs",

        "health": "/health",

        "api": settings.api_prefix
    }
