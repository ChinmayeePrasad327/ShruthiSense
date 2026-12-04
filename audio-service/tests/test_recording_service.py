
import io
import tempfile

from pathlib import Path

import numpy as np
import soundfile as sf

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.unit_of_work import UnitOfWork

from app.services.storage_service import StorageService
from app.services.recording_service import RecordingService


def create_test_audio():

    sample_rate = 22050

    duration = 2.0

    t = np.arange(
        int(sample_rate * duration)
    ) / sample_rate

    waveform = (
        0.3 * np.sin(
            2 * np.pi * 196 * t
        )
    )

    buffer = io.BytesIO()

    sf.write(
        buffer,
        waveform,
        sample_rate,
        format="WAV",
        subtype="PCM_16"
    )

    return buffer.getvalue()


def expect_error(
    error_type,
    operation
):

    try:

        operation()

    except error_type:

        return

    raise AssertionError(
        f"Expected {error_type.__name__}"
    )


def main():

    passed = 0

    def success(message):

        nonlocal passed

        passed += 1

        print(f"PASS: {message}")

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={
            "check_same_thread": False
        },
        poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):

        cursor = connection.cursor()

        cursor.execute(
            "PRAGMA foreign_keys=ON"
        )

        cursor.close()

    Base.metadata.create_all(engine)

    TestSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False
    )

    def uow_factory():

        return UnitOfWork(TestSession)

    try:

        with tempfile.TemporaryDirectory() as temp:

            upload_dir = Path(temp) / "uploads"

            storage = StorageService(
                upload_dir=upload_dir,
                max_upload_size=1024 * 1024
            )

            service = RecordingService(
                storage_service=storage,
                uow_factory=uow_factory
            )

            audio_bytes = create_test_audio()

            with uow_factory() as uow:

                project = (
                    uow.projects.create_project(
                        name="Recording Test Project"
                    )
                )

                project_id = project.id

            # =====================================
            # TEST 1: VALID RECORDING
            # =====================================

            recording = service.create_recording(
                project_id=project_id,
                file=io.BytesIO(audio_bytes),
                original_filename="mohanam.wav"
            )

            recording_id = recording.id

            assert recording.project_id == project_id

            assert recording.original_filename == (
                "mohanam.wav"
            )

            success("Valid recording creation")

            # =====================================
            # TEST 2: AUDIO DURATION
            # =====================================

            assert abs(
                recording.duration - 2.0
            ) < 0.05

            success("Audio duration extraction")

            # =====================================
            # TEST 3: FILE SIZE
            # =====================================

            assert recording.size_bytes == len(
                audio_bytes
            )

            success("File size metadata")

            # =====================================
            # TEST 4: STORAGE IDENTIFIER
            # =====================================

            stored_path = storage.get_file_path(
                recording_id
            )

            assert stored_path.parent.name == (
                recording_id
            )

            assert stored_path.exists()

            success("Database and storage ID consistency")

            # =====================================
            # TEST 5: DATABASE PERSISTENCE
            # =====================================

            with uow_factory() as uow:

                stored = uow.recordings.require(
                    recording_id
                )

                assert Path(
                    stored.original_path
                ) == stored_path

            success("Recording persistence")

            # =====================================
            # TEST 6: RETRIEVAL
            # =====================================

            retrieved = service.get_recording(
                recording_id
            )

            assert retrieved.id == recording_id

            success("Recording retrieval")

            # =====================================
            # TEST 7: PRIVATE PATH EXCLUSION
            # =====================================

            assert "original_path" not in (
                retrieved.model_dump()
            )

            success("Internal path excluded from response")

            # =====================================
            # TEST 8: DUPLICATE FILENAME
            # =====================================

            second = service.create_recording(
                project_id=project_id,
                file=io.BytesIO(audio_bytes),
                original_filename="mohanam.wav",
                recording_mode="accompanied"
            )

            assert second.id != recording_id

            assert second.recording_mode == (
                "accompanied"
            )

            success("Duplicate filename isolation")

            # =====================================
            # TEST 9: PAGINATION
            # =====================================

            page = service.list_recordings(
                project_id,
                offset=0,
                limit=1
            )

            assert page["total"] == 2

            assert len(page["items"]) == 1

            success("Recording pagination")

            # =====================================
            # TEST 10: DOWNLOAD INTEGRITY
            # =====================================

            download = service.get_download(
                recording_id
            )

            assert download["filename"] == (
                "mohanam.wav"
            )

            assert (
                download["file_path"].read_bytes()
                == audio_bytes
            )

            success("Original audio download integrity")

            # =====================================
            # TEST 11: MISSING PROJECT
            # =====================================

            before = set(upload_dir.iterdir())

            expect_error(
                LookupError,
                lambda: service.create_recording(
                    project_id="nonexistent",
                    file=io.BytesIO(audio_bytes),
                    original_filename="test.wav"
                )
            )

            assert set(upload_dir.iterdir()) == before

            success("Missing project rejected before upload")

            # =====================================
            # TEST 12: INVALID RECORDING MODE
            # =====================================

            expect_error(
                ValueError,
                lambda: service.create_recording(
                    project_id=project_id,
                    file=io.BytesIO(audio_bytes),
                    original_filename="test.wav",
                    recording_mode="invalid"
                )
            )

            assert set(upload_dir.iterdir()) == before

            success("Invalid recording mode rejected")

            # =====================================
            # TEST 13: INVALID AUDIO CONTENT
            # =====================================

            expect_error(
                ValueError,
                lambda: service.create_recording(
                    project_id=project_id,
                    file=io.BytesIO(
                        b"This is not an audio file."
                    ),
                    original_filename="fake.wav"
                )
            )

            assert set(upload_dir.iterdir()) == before

            success("Invalid audio rejected and cleaned")

            # =====================================
            # TEST 14: MISSING RECORDING
            # =====================================

            expect_error(
                LookupError,
                lambda: service.get_recording(
                    "nonexistent"
                )
            )

            success("Missing recording handled")

            # =====================================
            # TEST 15: MISSING STORED FILE
            # =====================================

            stored_path.unlink()

            expect_error(
                LookupError,
                lambda: service.get_download(
                    recording_id
                )
            )

            success("Missing physical file handled")

            # =====================================
            # TEST 16: DATABASE COUNT
            # =====================================

            with uow_factory() as uow:

                total = (
                    uow.recordings.count_by_project(
                        project_id
                    )
                )

                assert total == 2

            success("Failed uploads created no database records")

    finally:

        engine.dispose()

    print("\n" + "=" * 50)

    print(
        f"Recording service tests passed: {passed}/16"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
