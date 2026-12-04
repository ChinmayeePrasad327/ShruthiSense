
from datetime import datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)


# =============================================
# SUPPORTED JOB STATES
# =============================================

JobStatus = Literal[
    "queued",
    "running",
    "awaiting_tonic_confirmation",
    "completed",
    "failed",
    "cancelled"
]


# =============================================
# PUBLIC PROCESSING JOB RESPONSE
# =============================================

class JobResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: str

    recording_id: str

    job_type: str

    status: JobStatus

    progress: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False
    )

    current_stage: str | None = None

    error_message: str | None = None

    created_at: datetime

    started_at: datetime | None = None

    completed_at: datetime | None = None


# =============================================
# PREPARATION RESPONSE
# =============================================

class PreparationResponse(BaseModel):

    job: JobResponse

    tonic_candidates: dict[str, Any]

    separation_applied: bool

    audio: dict[str, Any]

    preparation_seconds: float = Field(
        ge=0,
        allow_inf_nan=False
    )
