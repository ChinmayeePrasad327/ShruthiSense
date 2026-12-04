from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


RecordingMode = Literal["solo", "accompanied"]


class RecordingResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: str

    project_id: str

    original_filename: str

    recording_mode: RecordingMode

    duration: float | None = None

    sample_rate: int | None = None

    channels: int | None = None

    size_bytes: int | None = None

    created_at: datetime