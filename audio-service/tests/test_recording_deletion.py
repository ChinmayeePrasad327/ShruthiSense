
import io
import tempfile

from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.unit_of_work import UnitOfWork

import app.models

from app.services.storage_service import StorageService
from app.services.recording_service import RecordingService

from app.services.deletion_storage_service import (
    DeletionStorageService
)

from app.services.recording_deletion_service import (
    RecordingDeletionService,
    RecordingDeletionConflictError
)


# =============================================
# GENERATE SYNTHETIC TEST AUDIO
# =============================================

def generate_audio():

    sample_rate = 22050

    timestamps = (
        np.arange(sample_rate * 2)
        / sample_rate
    )

    waveform = (
        0.3 * np.sin(
            2 * np.pi * 196 * timestamps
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


# =============================================
# MAIN TEST FUNCTION
# =============================================

def main():

    passed = 0

    def success(message):

        nonlocal passed

        passed += 1

        print(f"PASS: {message}")

    # =========================================
    # ISOLATED TEST DATABASE
    # =========================================

    engine = create_engine(
        "sqlite://",
        connect_args={
            "check_same_thread": False
        },
        poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(
        dbapi_connection,
        connection_record
    ):

        cursor = dbapi_connection.cursor()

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

        return UnitOfWork(
            session_factory=TestSession
        )

    audio_bytes = generate_audio()

    try:

        with tempfile.TemporaryDirectory() as temp:

            upload_dir = (
                Path(temp) / "uploads"
            )

            storage = StorageService(
                upload_dir=upload_dir,
                max_upload_size=1024 * 1024
            )

            recording_service = RecordingService(
                storage_service=storage,
                uow_factory=uow_factory
            )

            deletion_storage = (
                DeletionStorageService(
                    storage_service=storage
                )
            )

            deletion_service = (
                RecordingDeletionService(
                    uow_factory=uow_factory,
                    deletion_storage=deletion_storage
                )
            )

            # Create an isolated test project.

            with uow_factory() as uow:

                project = (
                    uow.projects.create_project(
                        name="Deletion Test Project"
                    )
                )

                project_id = project.id

            def create_recording():

                return (
                    recording_service.create_recording(
                        project_id=project_id,
                        file=io.BytesIO(audio_bytes),
                        original_filename="test.wav",
                        recording_mode="solo"
                    )
                )

            # =================================
            # TEST 1: SUCCESSFUL DELETION
            # =================================

            recording = create_recording()

            recording_id = recording.id

            original_path = (
                storage.get_file_path(recording_id)
            )

            assert original_path.exists()

            result = (
                deletion_service.delete_recording(
                    recording_id
                )
            )

            assert result["deleted"] is True

            assert not original_path.exists()

            assert not original_path.parent.exists()

            with uow_factory() as uow:

                assert (
                    uow.recordings.get(recording_id)
                    is None
                )

            success(
                "Successful database and file deletion"
            )

            # =================================
            # TEST 2: TRASH CLEANUP
            # =================================

            trash_dir = upload_dir / ".trash"

            assert (
                not trash_dir.exists()
                or not list(trash_dir.iterdir())
            )

            success(
                "Staged storage cleaned"
            )

            # =================================
            # TEST 3: REPEATED DELETION
            # =================================

            try:

                deletion_service.delete_recording(
                    recording_id
                )

                raise AssertionError(
                    "Expected LookupError"
                )

            except LookupError:

                success(
                    "Repeated deletion rejected"
                )

            # =================================
            # TEST 4: MISSING RECORDING
            # =================================

            try:

                deletion_service.delete_recording(
                    "nonexistent"
                )

                raise AssertionError(
                    "Expected LookupError"
                )

            except LookupError:

                success(
                    "Missing recording handled"
                )

            # =================================
            # TEST 5: DEPENDENT JOB PROTECTION
            # =================================

            protected = create_recording()

            protected_path = (
                storage.get_file_path(protected.id)
            )

            with uow_factory() as uow:

                uow.jobs.create_job(
                    recording_id=protected.id,
                    job_type="analysis"
                )

            try:

                deletion_service.delete_recording(
                    protected.id
                )

                raise AssertionError(
                    "Expected deletion conflict"
                )

            except RecordingDeletionConflictError:

                success(
                    "Dependent job prevents deletion"
                )

            # =================================
            # TEST 6: PROTECTED RESOURCE INTEGRITY
            # =================================

            assert protected_path.exists()

            assert (
                protected_path.read_bytes()
                == audio_bytes
            )

            with uow_factory() as uow:

                saved = uow.recordings.require(
                    protected.id
                )

                assert len(saved.jobs) == 1

            success(
                "Protected recording remains intact"
            )

            # =================================
            # TEST 7: DATABASE COMMIT FAILURE
            # =================================

            rollback_recording = create_recording()

            rollback_path = storage.get_file_path(
                rollback_recording.id
            )

            with patch.object(
                TestSession.class_,
                "commit",
                side_effect=RuntimeError(
                    "Simulated database commit failure"
                )
            ):

                try:

                    deletion_service.delete_recording(
                        rollback_recording.id
                    )

                    raise AssertionError(
                        "Expected database failure"
                    )

                except RuntimeError as exc:

                    assert (
                        "Simulated database commit failure"
                        in str(exc)
                    )

            assert rollback_path.exists()

            assert (
                rollback_path.read_bytes()
                == audio_bytes
            )

            with uow_factory() as uow:

                assert (
                    uow.recordings.get(
                        rollback_recording.id
                    )
                    is not None
                )

            success(
                "Database failure restores original file"
            )

            # =================================
            # TEST 8: ROLLBACK TRASH CONSISTENCY
            # =================================

            assert (
                not trash_dir.exists()
                or not list(trash_dir.iterdir())
            )

            success(
                "Rollback leaves no staged files"
            )

            # =================================
            # TEST 9: MISSING PHYSICAL STORAGE
            # =================================

            missing = create_recording()

            storage.delete_upload(
                missing.id
            )

            result = (
                deletion_service.delete_recording(
                    missing.id
                )
            )

            assert result["deleted"] is True

            with uow_factory() as uow:

                assert (
                    uow.recordings.get(missing.id)
                    is None
                )

            success(
                "Missing physical storage handled"
            )

            # =================================
            # TEST 10: FINAL CLEANUP FAILURE
            # =================================

            cleanup_recording = create_recording()

            with patch.object(
                deletion_storage,
                "finalize_deletion",
                side_effect=OSError(
                    "Simulated cleanup failure"
                )
            ):

                result = (
                    deletion_service.delete_recording(
                        cleanup_recording.id
                    )
                )

                assert result["deleted"] is True

            with uow_factory() as uow:

                assert (
                    uow.recordings.get(
                        cleanup_recording.id
                    )
                    is None
                )

            staged_directories = list(
                trash_dir.iterdir()
            )

            assert len(staged_directories) == 1

            staged_file = (
                staged_directories[0]
                / "original.wav"
            )

            assert staged_file.exists()

            assert (
                staged_file.read_bytes()
                == audio_bytes
            )

            success(
                "Cleanup failure preserves recoverable files"
            )

            # =================================
            # TEST 11: STORAGE ID VALIDATION
            # =================================

            try:

                deletion_storage.stage_recording(
                    "../invalid"
                )

                raise AssertionError(
                    "Expected invalid ID rejection"
                )

            except ValueError:

                success(
                    "Unsafe storage ID rejected"
                )

    finally:

        engine.dispose()

    # =========================================
    # FINAL TEST SUMMARY
    # =========================================

    print("\n" + "=" * 50)

    print(
        f"Recording deletion tests passed: {passed}/11"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
