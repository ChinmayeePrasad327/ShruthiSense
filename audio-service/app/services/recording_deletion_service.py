
import logging

from app.db.unit_of_work import UnitOfWork

from app.services.deletion_storage_service import (
    DeletionStorageService
)


logger = logging.getLogger(__name__)


class RecordingDeletionConflictError(RuntimeError):

    pass


class RecordingDeletionService:

    def __init__(
        self,
        uow_factory=None,
        deletion_storage=None
    ):

        self.uow_factory = (
            uow_factory or UnitOfWork
        )

        self.deletion_storage = (
            deletion_storage
            or DeletionStorageService()
        )

    def delete_recording(
        self,
        recording_id: str
    ):

        staged = None

        try:

            with self.uow_factory() as uow:

                recording = (
                    uow.recordings.require(
                        recording_id
                    )
                )

                # Protect dependent resources.

                if (
                    recording.jobs
                    or recording.analyses
                    or recording.stems
                    or recording.exports
                ):

                    raise RecordingDeletionConflictError(
                        "Recording contains dependent "
                        "processing resources."
                    )

                # Stage original media for deletion.

                staged = (
                    self.deletion_storage.stage_recording(
                        recording_id
                    )
                )

                # Delete database entity.

                uow.recordings.delete(
                    recording_id
                )

            # Database commit has succeeded.

        except Exception:

            # Restore staged media if persistence fails.

            if staged is not None:

                try:

                    self.deletion_storage.restore_recording(
                        staged
                    )

                except Exception:

                    logger.exception(
                        "Failed to restore recording: %s",
                        recording_id
                    )

            raise

        # Permanently remove staged media only
        # after successful database commit.

        try:

            self.deletion_storage.finalize_deletion(
                staged
            )

        except Exception:

            logger.exception(
                "Recording deleted from database, "
                "but staged storage cleanup failed: %s",
                recording_id
            )

        return {
            "recording_id": recording_id,
            "deleted": True
        }
