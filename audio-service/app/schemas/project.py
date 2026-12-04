
from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator
)


class ProjectCreate(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    name: str = Field(
        min_length=1,
        max_length=150
    )

    description: str | None = Field(
        default=None,
        max_length=2000
    )

    @field_validator("name", mode="before")
    @classmethod
    def validate_name(cls, value):

        if isinstance(value, str):

            value = value.strip()

        return value


class ProjectUpdate(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=150
    )

    description: str | None = Field(
        default=None,
        max_length=2000
    )

    @field_validator("name", mode="before")
    @classmethod
    def validate_name(cls, value):

        if isinstance(value, str):

            value = value.strip()

        return value


class ProjectResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: str

    name: str

    description: str | None

    created_at: datetime

    updated_at: datetime
