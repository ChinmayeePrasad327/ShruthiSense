
import shutil
import uuid

from pathlib import Path

from app.services.storage_service import StorageService


class DeletionStorageService:

    def __init__(self, storage_service=None):

        self.storage = (
            storage_service or StorageService()
        )

    def stage_recording(self, recording_id: str):

        source = self.storage.resolve_storage_directory(
            recording_id
        )

        if not source.exists():

            return None

        if not source.is_dir():

            raise RuntimeError(
                "Invalid recording storage directory."
            )

        trash_root = source.parent / ".trash"

        if trash_root.is_symlink():

            raise RuntimeError(
                "Invalid trash storage directory."
            )

        trash_root.mkdir(
            parents=True,
            exist_ok=True
        )

        destination = trash_root / (
            f"{recording_id}_{uuid.uuid4().hex}"
        )

        source.rename(destination)

        return {
            "recording_id": recording_id,
            "source": source,
            "destination": destination
        }

    def restore_recording(self, staged):

        if staged is None:

            return

        source = Path(staged["source"])
        destination = Path(staged["destination"])

        if source.exists():

            raise RuntimeError(
                "Cannot restore recording: "
                "original directory already exists."
            )

        if not destination.exists():

            raise RuntimeError(
                "Staged recording no longer exists."
            )

        destination.rename(source)

    def finalize_deletion(self, staged):

        if staged is None:

            return

        destination = Path(staged["destination"])

        if destination.is_symlink():

            raise RuntimeError(
                "Invalid staged recording directory."
            )

        if destination.exists():

            shutil.rmtree(destination)
