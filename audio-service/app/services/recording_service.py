
import logging
import math
import uuid

from pathlib import Path
from typing import BinaryIO

import numpy as np

from app.core.audio_loader import load_audio
from app.core.media_metadata import extract_media_metadata

from app.db.unit_of_work import UnitOfWork

from app.schemas.recording import RecordingResponse

from app.services.storage_service import StorageService


logger = logging.getLogger(__name__)


class RecordingService:

    SUPPORTED_MODES = {
        "solo",
        "accompanied"
    }

    # =============================================
    # CONSTRUCTOR
    # =============================================

    def __init__(
        self,
        storage_service=None,
        uow_factory=None,
        audio_loader=None,
        metadata_extractor=None
    ):

        self.storage = (
            storage_service or StorageService()
        )

        self.uow_factory = (
            uow_factory or UnitOfWork
        )

        self.audio_loader = (
            audio_loader or load_audio
        )

        self.metadata_extractor = (
            metadata_extractor or extract_media_metadata
        )

    # =============================================
    # CREATE RECORDING
    # =============================================

    def create_recording(
        self,
        project_id: str,
        file: BinaryIO,
        original_filename: str,
        recording_mode: str = "solo"
    ):

        if recording_mode not in self.SUPPORTED_MODES:

            raise ValueError(
                "Invalid recording mode."
            )

        # Validate project before writing files.

        with self.uow_factory() as uow:

            uow.projects.require(project_id)

        # Generate a unique recording identifier.

        recording_id = uuid.uuid4().hex

        # Store the original uploaded media.

        stored = self.storage.save_upload(
            file=file,
            original_filename=original_filename,
            storage_id=recording_id
        )

        try:

            # =====================================
            # EXTRACT ORIGINAL MEDIA METADATA
            # =====================================

            try:

                metadata = self.metadata_extractor(
                    stored["file_path"]
                )

            except ValueError as exc:

                raise ValueError(
                    "The uploaded file does not contain "
                    "valid audio stream metadata."
                ) from exc

            # =====================================
            # DECODE AND VALIDATE AUDIO CONTENT
            # =====================================

            try:

                audio = self.audio_loader(
                    stored["file_path"]
                )

            except (RuntimeError, ValueError) as exc:

                raise ValueError(
                    "The uploaded file does not contain "
                    "valid decodable audio."
                ) from exc

            duration = float(
                audio["duration"]
            )

            waveform = audio["waveform"]

            if (
                not math.isfinite(duration)
                or duration <= 0
                or len(waveform) == 0
                or not np.all(np.isfinite(waveform))
            ):

                raise ValueError(
                    "Invalid audio content."
                )

            # =====================================
            # DATABASE PERSISTENCE
            # =====================================

            # Revalidate the project because it could
            # have been deleted during audio decoding.

            with self.uow_factory() as uow:

                uow.projects.require(project_id)

                recording = (
                    uow.recordings.create_recording(
                        id=recording_id,
                        project_id=project_id,
                        original_filename=original_filename,
                        original_path=stored["file_path"],
                        recording_mode=recording_mode,

                        # Duration of decoded waveform.
                        duration=duration,

                        # Original media properties.
                        sample_rate=metadata["sample_rate"],
                        channels=metadata["channels"],

                        # Original uploaded file size.
                        size_bytes=stored["size_bytes"]
                    )
                )

                result = RecordingResponse.model_validate(
                    recording
                )

            return result

        except Exception:

            # Compensating filesystem operation.
            #
            # If metadata extraction, audio decoding,
            # validation or database persistence fails,
            # remove the newly uploaded file.

            try:

                self.storage.delete_upload(
                    recording_id
                )

            except Exception:

                logger.exception(
                    "Failed to clean recording storage: %s",
                    recording_id
                )

            raise

    # =============================================
    # RETRIEVE RECORDING
    # =============================================

    def get_recording(
        self,
        recording_id: str
    ):

        with self.uow_factory() as uow:

            recording = uow.recordings.require(
                recording_id
            )

            return RecordingResponse.model_validate(
                recording
            )

    # =============================================
    # LIST RECORDINGS
    # =============================================

    def list_recordings(
        self,
        project_id: str,
        offset: int = 0,
        limit: int = 20
    ):

        with self.uow_factory() as uow:

            uow.projects.require(project_id)

            recordings = (
                uow.recordings.list_by_project(
                    project_id=project_id,
                    offset=offset,
                    limit=limit
                )
            )

            total = (
                uow.recordings.count_by_project(
                    project_id
                )
            )

            items = [
                RecordingResponse.model_validate(recording)
                for recording in recordings
            ]

        return {
            "items": items,
            "total": total,
            "offset": offset,
            "limit": limit
        }

    # =============================================
    # DOWNLOAD RECORDING
    # =============================================

    def get_download(
        self,
        recording_id: str
    ):

        with self.uow_factory() as uow:

            recording = uow.recordings.require(
                recording_id
            )

            filename = recording.original_filename

            expected_path = Path(
                recording.original_path
            ).resolve()

        try:

            file_path = self.storage.get_file_path(
                recording_id
            )

        except FileNotFoundError as exc:

            raise LookupError(
                "Original recording file not found."
            ) from exc

        if file_path.resolve() != expected_path:

            raise RuntimeError(
                "Recording storage metadata mismatch."
            )

        return {
            "file_path": file_path,
            "filename": filename
        }
