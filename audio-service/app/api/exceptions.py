
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from sqlalchemy.exc import IntegrityError

from app.repositories.job_repository import (
    JobConflictError
)


logger = logging.getLogger(__name__)


def error_response(
    status_code,
    message,
    error_code,
    details=None
):

    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "message": message,
            "error_code": error_code,
            "details": details
        }
    )


def register_exception_handlers(app: FastAPI):

    @app.exception_handler(LookupError)
    async def not_found_handler(
        request: Request,
        exc: LookupError
    ):

        return error_response(
            404,
            str(exc),
            "NOT_FOUND"
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(
        request: Request,
        exc: ValueError
    ):

        return error_response(
            400,
            str(exc),
            "INVALID_INPUT"
        )

    @app.exception_handler(JobConflictError)
    async def conflict_handler(
        request: Request,
        exc: JobConflictError
    ):

        return error_response(
            409,
            "The job was modified concurrently.",
            "JOB_CONFLICT"
        )

    @app.exception_handler(IntegrityError)
    async def integrity_error_handler(
        request: Request,
        exc: IntegrityError
    ):

        logger.warning(
            "Database integrity violation"
        )

        return error_response(
            409,
            "Database integrity constraint violated.",
            "DATABASE_CONFLICT"
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError
    ):

        details = [
            {
                "location": list(error["loc"]),
                "message": error["msg"],
                "type": error["type"]
            }
            for error in exc.errors()
        ]

        return error_response(
            422,
            "Request validation failed.",
            "VALIDATION_ERROR",
            jsonable_encoder(details)
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request,
        exc: Exception
    ):

        logger.error(
            "Unhandled application exception",
            exc_info=(
                type(exc),
                exc,
                exc.__traceback__
            )
        )

        return error_response(
            500,
            "An unexpected server error occurred.",
            "INTERNAL_SERVER_ERROR"
        )
