
from functools import lru_cache
from pathlib import Path

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


class Settings(BaseSettings):

    app_name: str = "ShrutiSense"

    app_version: str = "1.0.0"

    environment: str = "development"

    debug: bool = False

    api_prefix: str = "/api/v1"

    storage_dir: Path = (
        PROJECT_ROOT / "storage"
    )

    max_upload_size_mb: int = 100

    allowed_audio_extensions: tuple[str, ...] = (
        ".wav",
        ".mp3",
        ".flac",
        ".m4a",
        ".mp4",
        ".ogg"
    )

    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SHRUTISENSE_",
        extra="ignore"
    )

    @property
    def max_upload_size_bytes(self):

        return (
            self.max_upload_size_mb
            * 1024
            * 1024
        )

    @property
    def uploads_dir(self):

        return self.storage_dir / "uploads"

    @property
    def analyses_dir(self):

        return self.storage_dir / "analyses"


@lru_cache
def get_settings():

    return Settings()


settings = get_settings()
