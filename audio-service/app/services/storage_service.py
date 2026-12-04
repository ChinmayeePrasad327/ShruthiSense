
import re
import shutil
import uuid

from pathlib import Path
from typing import BinaryIO

from app.config import settings


class StorageService:

    CHUNK_SIZE = 1024 * 1024  # 1 MB

    def __init__(
        self,
        upload_dir=None,
        max_upload_size=None,
        allowed_extensions=None
    ):

        self.upload_dir = Path(
            upload_dir
            if upload_dir is not None
            else settings.uploads_dir
        ).resolve()

        self.max_upload_size = (
            max_upload_size
            if max_upload_size is not None
            else settings.max_upload_size_bytes
        )

        extensions = (
            allowed_extensions
            if allowed_extensions is not None
            else settings.allowed_audio_extensions
        )

        self.allowed_extensions = {
            "." + extension.lower().lstrip(".")
            for extension in extensions
        }

        if self.max_upload_size <= 0:
            raise ValueError(
                "Maximum upload size must be positive."
            )

        self.upload_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # ============================================
    # FILENAME VALIDATION
    # ============================================

    def validate_filename(self, filename: str):

        if not filename or not filename.strip():

            raise ValueError(
                "Filename cannot be empty."
            )

        if len(filename) > 255:

            raise ValueError(
                "Filename is too long."
            )

        if (
            "/" in filename
            or "\\" in filename
            or ":" in filename
            or filename in {".", ".."}
            or any(ord(char) < 32 for char in filename)
        ):

            raise ValueError(
                "Invalid filename."
            )

        extension = Path(filename).suffix.lower()

        if extension not in self.allowed_extensions:

            raise ValueError(
                f"Unsupported file extension: {extension}"
            )

        return extension

    # ============================================
    # STORAGE IDENTIFIER VALIDATION
    # ============================================

    def validate_storage_id(self, storage_id: str):

        if not isinstance(storage_id, str):

            raise ValueError(
                "Invalid storage identifier."
            )

        if not re.fullmatch(
            r"[a-f0-9]{32}",
            storage_id
        ):

            raise ValueError(
                "Invalid storage identifier."
            )

        return storage_id

    # ============================================
    # SAFE PATH RESOLUTION
    # ============================================

    def resolve_storage_directory(
        self,
        storage_id: str
    ):

        self.validate_storage_id(storage_id)

        candidate = self.upload_dir / storage_id

        if candidate.is_symlink():

            raise ValueError(
                "Symbolic links are not permitted."
            )

        directory = candidate.resolve()

        if directory.parent != self.upload_dir:

            raise ValueError(
                "Invalid storage path."
            )

        return directory

    # ============================================
    # SAVE UPLOADED FILE
    # ============================================

    def save_upload(
        self,
        file: BinaryIO,
        original_filename: str,
        storage_id: str | None = None
    ):

        extension = self.validate_filename(
            original_filename
        )

        if storage_id is None:
            storage_id = uuid.uuid4().hex

        directory = self.resolve_storage_directory(
            storage_id
        )

        # Never overwrite an existing recording.
        directory.mkdir(
            parents=False,
            exist_ok=False
        )

        temporary_path = directory / "original.part"

        final_path = directory / (
            f"original{extension}"
        )

        total_bytes = 0

        try:

            with temporary_path.open("xb") as destination:

                while True:

                    chunk = file.read(self.CHUNK_SIZE)

                    if not chunk:
                        break

                    total_bytes += len(chunk)

                    if total_bytes > self.max_upload_size:

                        raise ValueError(
                            "Uploaded file exceeds the "
                            "maximum allowed size."
                        )

                    destination.write(chunk)

            if total_bytes == 0:

                raise ValueError(
                    "Uploaded file is empty."
                )

            # Publish the completed upload.
            temporary_path.replace(final_path)

            return {
                "storage_id": storage_id,
                "original_filename": original_filename,
                "stored_filename": final_path.name,
                "file_path": str(final_path),
                "extension": extension,
                "size_bytes": total_bytes,
                "size_mb": total_bytes / (1024 ** 2)
            }

        except Exception:

            # Remove incomplete uploads.
            shutil.rmtree(directory)

            raise

    # ============================================
    # RETRIEVE STORED FILE
    # ============================================

    def get_file_path(
        self,
        storage_id: str
    ):

        directory = self.resolve_storage_directory(
            storage_id
        )

        if not directory.is_dir():

            raise FileNotFoundError(
                "Recording storage directory not found."
            )

        files = [
            path
            for path in directory.iterdir()
            if (
                path.is_file()
                and not path.is_symlink()
                and path.stem == "original"
                and path.suffix.lower()
                in self.allowed_extensions
            )
        ]

        if len(files) != 1:

            raise FileNotFoundError(
                "A unique stored recording was not found."
            )

        return files[0]

    # ============================================
    # DELETE STORED FILE
    # ============================================

    def delete_upload(
        self,
        storage_id: str
    ):

        directory = self.resolve_storage_directory(
            storage_id
        )

        if not directory.exists():

            return False

        if not directory.is_dir():

            raise ValueError(
                "Invalid recording storage directory."
            )

        shutil.rmtree(directory)

        return True
