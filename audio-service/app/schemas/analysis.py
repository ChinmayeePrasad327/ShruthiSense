
from datetime import datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator
)


# =============================================
# ANALYSIS PREPARATION REQUEST
# =============================================

class PrepareAnalysisRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )


# =============================================
# TONIC CONFIRMATION REQUEST
# =============================================

class ConfirmTonicRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    tonic_frequency: float = Field(
        ge=50,
        le=1000,
        allow_inf_nan=False,
        description="Confirmed tonic frequency in Hz"
    )

    target_raga: str | None = Field(
        default=None,
        max_length=150
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )

    include_contour: bool = True

    @field_validator("target_raga", mode="before")
    @classmethod
    def normalize_target_raga(cls, value):

        if isinstance(value, str):

            value = value.strip()

            if not value:

                raise ValueError(
                    "Target raga cannot be empty."
                )

        return value


# =============================================
# TONIC CONFIRMATION RESPONSE
# =============================================

class TonicConfirmationResponse(BaseModel):

    job_id: str

    recording_id: str

    analysis_id: str

    status: Literal["completed"]

    tonic_frequency: float

    target_raga: str | None = None


# =============================================
# ANALYSIS DATABASE RESPONSE
# =============================================

class AnalysisResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: str

    recording_id: str

    preparation_id: str | None = None

    tonic_frequency: float

    tonic_method: str

    target_raga: str | None = None

    predicted_raga: str | None = None

    prediction_score: float | None = None

    separation_applied: bool

    summary: dict[str, Any] = Field(
        default_factory=dict
    )

    created_at: datetime


# =============================================
# COMPLETE ANALYSIS RESPONSE
# =============================================

class AnalysisDetailResponse(BaseModel):

    metadata: AnalysisResponse

    result: dict[str, Any]


# =============================================
# RAGA KNOWLEDGE RESPONSE
# =============================================

class RagaKnowledgeResponse(BaseModel):

    name: str

    arohana: list[int]

    avarohana: list[int]

    pitch_classes: list[int]
