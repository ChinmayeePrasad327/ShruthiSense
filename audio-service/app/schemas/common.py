
from datetime import datetime
from typing import Generic, TypeVar

from pydantic import BaseModel


T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):

    success: bool = True

    message: str

    data: T | None = None


class ErrorResponse(BaseModel):

    success: bool = False

    message: str

    error_code: str

    details: list[dict] | None = None


class PaginatedResponse(BaseModel, Generic[T]):

    items: list[T]

    total: int

    offset: int

    limit: int


class HealthResponse(BaseModel):

    status: str

    application: str

    version: str

    environment: str

    database: str

    timestamp: datetime
