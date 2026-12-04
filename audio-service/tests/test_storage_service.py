
import io
import tempfile
import uuid

from pathlib import Path

from app.services.storage_service import StorageService


class BrokenUpload(io.BytesIO):

    def read(self, size=-1):

        raise OSError(
            "Simulated upload failure."
        )


def main():

    passed = 0

    def success(message):

        nonlocal passed

        passed += 1

        print(f"PASS: {message}")

    def expect_error(
        exception_type,
        function,
        *args,
        **kwargs
    ):

        try:

            function(*args, **kwargs)

        except exception_type:

            return

        raise AssertionError(
            f"Expected {exception_type.__name__}"
        )

    with tempfile.TemporaryDirectory() as temp_dir:

        root = Path(temp_dir)

        storage = StorageService(
            upload_dir=root / "uploads",
            max_upload_size=1024,
            allowed_extensions=[
                "wav",
                "mp3",
                "flac",
                "m4a",
                "mp4",
                "ogg"
            ]
        )

        # ========================================
        # TEST 1: INITIALIZATION
        # ========================================

        assert storage.upload_dir.exists()

        success("Storage initialization")

        # ========================================
        # TEST 2: VALID UPLOAD
        # ========================================

        content = b"sample audio bytes"

        result = storage.save_upload(
            io.BytesIO(content),
            "recording.wav"
        )

        storage_id = result["storage_id"]

        path = Path(result["file_path"])

        assert path.exists()
        assert path.read_bytes() == content

        assert result["size_bytes"] == len(content)

        success("Valid upload")

        # ========================================
        # TEST 3: ORIGINAL FILENAME
        # ========================================

        assert (
            result["original_filename"]
            == "recording.wav"
        )

        assert path.name == "original.wav"

        success("Original filename preservation")

        # ========================================
        # TEST 4: DUPLICATE FILENAMES
        # ========================================

        second = storage.save_upload(
            io.BytesIO(b"different audio"),
            "recording.wav"
        )

        assert (
            second["storage_id"] != storage_id
        )

        assert (
            second["file_path"] != result["file_path"]
        )

        assert path.read_bytes() == content

        success("Duplicate filename isolation")

        # ========================================
        # TEST 5: CASE INSENSITIVE EXTENSION
        # ========================================

        uppercase = storage.save_upload(
            io.BytesIO(b"audio"),
            "RECORDING.MP3"
        )

        assert uppercase["extension"] == ".mp3"

        success("Case-insensitive extensions")

        # ========================================
        # TEST 6: UNSUPPORTED EXTENSION
        # ========================================

        expect_error(
            ValueError,
            storage.save_upload,
            io.BytesIO(b"invalid"),
            "malicious.exe"
        )

        success("Unsupported extension rejected")

        # ========================================
        # TEST 7: PATH TRAVERSAL
        # ========================================

        for filename in [
            "../recording.wav",
            "../../recording.wav",
            "..\\recording.wav",
            "C:\\recording.wav"
        ]:

            expect_error(
                ValueError,
                storage.save_upload,
                io.BytesIO(b"audio"),
                filename
            )

        success("Path traversal rejected")

        # ========================================
        # TEST 8: EMPTY FILENAME
        # ========================================

        expect_error(
            ValueError,
            storage.save_upload,
            io.BytesIO(b"audio"),
            ""
        )

        success("Empty filename rejected")

        # ========================================
        # TEST 9: EMPTY FILE CLEANUP
        # ========================================

        empty_id = uuid.uuid4().hex

        expect_error(
            ValueError,
            storage.save_upload,
            io.BytesIO(b""),
            "empty.wav",
            empty_id
        )

        assert not (
            storage.upload_dir / empty_id
        ).exists()

        success("Empty upload rejected and cleaned")

        # ========================================
        # TEST 10: MAXIMUM FILE SIZE
        # ========================================

        boundary = storage.save_upload(
            io.BytesIO(b"x" * 1024),
            "boundary.wav"
        )

        assert boundary["size_bytes"] == 1024

        success("Maximum allowed size accepted")

        # ========================================
        # TEST 11: OVERSIZED FILE CLEANUP
        # ========================================

        oversized_id = uuid.uuid4().hex

        expect_error(
            ValueError,
            storage.save_upload,
            io.BytesIO(b"x" * 1025),
            "oversized.wav",
            oversized_id
        )

        assert not (
            storage.upload_dir / oversized_id
        ).exists()

        success("Oversized upload rejected and cleaned")

        # ========================================
        # TEST 12: INVALID STORAGE ID
        # ========================================

        expect_error(
            ValueError,
            storage.get_file_path,
            "../../outside"
        )

        expect_error(
            ValueError,
            storage.delete_upload,
            "../outside"
        )

        success("Invalid storage identifier rejected")

        # ========================================
        # TEST 13: DUPLICATE STORAGE ID
        # ========================================

        expect_error(
            FileExistsError,
            storage.save_upload,
            io.BytesIO(b"overwrite attempt"),
            "recording.wav",
            storage_id
        )

        assert path.read_bytes() == content

        success("Existing recording protected")

        # ========================================
        # TEST 14: UPLOAD FAILURE RECOVERY
        # ========================================

        broken_id = uuid.uuid4().hex

        expect_error(
            OSError,
            storage.save_upload,
            BrokenUpload(),
            "broken.wav",
            broken_id
        )

        assert not (
            storage.upload_dir / broken_id
        ).exists()

        success("Upload failure cleanup")

        # ========================================
        # TEST 15: FILE RETRIEVAL
        # ========================================

        retrieved = storage.get_file_path(
            storage_id
        )

        assert retrieved == path

        success("Stored file retrieval")

        # ========================================
        # TEST 16: MISSING FILE
        # ========================================

        expect_error(
            FileNotFoundError,
            storage.get_file_path,
            uuid.uuid4().hex
        )

        success("Missing file handling")

        # ========================================
        # TEST 17: PARTIAL FILES
        # ========================================

        assert not list(
            storage.upload_dir.rglob("*.part")
        )

        success("No incomplete upload artifacts")

        # ========================================
        # TEST 18: FILE DELETION
        # ========================================

        assert storage.delete_upload(storage_id)

        assert not path.exists()

        success("Stored recording deletion")

        # ========================================
        # TEST 19: REPEATED DELETION
        # ========================================

        assert (
            storage.delete_upload(storage_id)
            is False
        )

        success("Repeated deletion handled safely")

        # ========================================
        # TEST 20: MULTI-CHUNK UPLOAD
        # ========================================

        large_storage = StorageService(
            upload_dir=root / "large_uploads",
            max_upload_size=5 * 1024 * 1024
        )

        large_content = b"x" * (
            2 * 1024 * 1024 + 500
        )

        large_result = large_storage.save_upload(
            io.BytesIO(large_content),
            "large.wav"
        )

        large_path = Path(
            large_result["file_path"]
        )

        assert (
            large_result["size_bytes"]
            == len(large_content)
        )

        assert (
            large_path.read_bytes()
            == large_content
        )

        success("Multi-chunk upload integrity")

    print("\n" + "=" * 50)

    print(
        f"Storage service tests passed: {passed}/20"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
