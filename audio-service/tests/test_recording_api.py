
import io
import tempfile

from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from fastapi.testclient import TestClient

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.db.base import Base
from app.db.unit_of_work import UnitOfWork

from app.services.storage_service import StorageService
from app.services.recording_service import RecordingService


API = "/api/v1"


def generate_audio(
    frequency=196.0,
    duration=2.0,
    sample_rate=22050
):

    t = np.arange(
        int(duration * sample_rate)
    ) / sample_rate

    waveform = 0.3 * np.sin(
        2 * np.pi * frequency * t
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


def main():

    passed = 0

    def success(message):

        nonlocal passed

        passed += 1

        print(f"PASS: {message}")

    # ==========================================
    # ISOLATED TEST DATABASE
    # ==========================================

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

    audio_bytes = generate_audio()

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

            with (
                patch(
                    "app.api.routes.projects.UnitOfWork",
                    side_effect=uow_factory
                ),
                patch(
                    "app.api.routes.recordings.RecordingService",
                    return_value=service
                ),
                TestClient(app) as client
            ):

                # ==================================
                # TEST 1: CREATE PROJECT
                # ==================================

                response = client.post(
                    f"{API}/projects",
                    json={
                        "name": "Recording API Test"
                    }
                )

                assert response.status_code == 201

                project_id = (
                    response.json()["data"]["id"]
                )

                project_url = (
                    f"{API}/projects/{project_id}"
                )

                upload_url = (
                    f"{project_url}/recordings"
                )

                success("Test project creation")

                # ==================================
                # TEST 2: MULTIPART UPLOAD
                # ==================================

                response = client.post(
                    upload_url,
                    files={
                        "file": (
                            "mohanam.wav",
                            audio_bytes,
                            "audio/wav"
                        )
                    },
                    data={
                        "recording_mode": "solo"
                    }
                )

                assert response.status_code == 201, (
                    response.text
                )

                body = response.json()

                assert body["success"] is True

                recording = body["data"]

                recording_id = recording["id"]

                recording_url = (
                    f"{API}/recordings/{recording_id}"
                )

                success("Multipart audio upload")

                # ==================================
                # TEST 3: RESPONSE METADATA
                # ==================================

                assert recording["project_id"] == (
                    project_id
                )

                assert recording["original_filename"] == (
                    "mohanam.wav"
                )

                assert recording["recording_mode"] == (
                    "solo"
                )

                assert abs(
                    recording["duration"] - 2.0
                ) < 0.05

                assert recording["size_bytes"] == (
                    len(audio_bytes)
                )

                success("Recording response metadata")

                # ==================================
                # TEST 4: INTERNAL PATH PROTECTION
                # ==================================

                assert "original_path" not in recording

                assert "file_path" not in recording

                success("Internal storage path hidden")

                # ==================================
                # TEST 5: RECORDING RETRIEVAL
                # ==================================

                response = client.get(recording_url)

                assert response.status_code == 200

                assert (
                    response.json()["data"]["id"]
                    == recording_id
                )

                success("Recording retrieval")

                # ==================================
                # TEST 6: PROJECT RECORDING LIST
                # ==================================

                response = client.get(upload_url)

                assert response.status_code == 200

                page = response.json()["data"]

                assert page["total"] == 1

                assert len(page["items"]) == 1

                success("Project recording list")

                # ==================================
                # TEST 7: ORIGINAL FILE DOWNLOAD
                # ==================================

                response = client.get(
                    f"{recording_url}/download"
                )

                assert response.status_code == 200

                assert response.content == audio_bytes

                assert "mohanam.wav" in (
                    response.headers[
                        "content-disposition"
                    ]
                )

                success("Binary download integrity")

                # ==================================
                # TEST 8: DUPLICATE FILENAME
                # ==================================

                response = client.post(
                    upload_url,
                    files={
                        "file": (
                            "mohanam.wav",
                            audio_bytes,
                            "audio/wav"
                        )
                    },
                    data={
                        "recording_mode": "accompanied"
                    }
                )

                assert response.status_code == 201

                second = response.json()["data"]

                assert second["id"] != recording_id

                assert second["recording_mode"] == (
                    "accompanied"
                )

                success("Duplicate filename isolation")

                # ==================================
                # TEST 9: PAGINATION
                # ==================================

                first_page = client.get(
                    upload_url,
                    params={
                        "offset": 0,
                        "limit": 1
                    }
                )

                second_page = client.get(
                    upload_url,
                    params={
                        "offset": 1,
                        "limit": 1
                    }
                )

                assert first_page.status_code == 200
                assert second_page.status_code == 200

                first = first_page.json()["data"]
                second_page_data = (
                    second_page.json()["data"]
                )

                assert first["total"] == 2

                assert len(first["items"]) == 1

                assert len(
                    second_page_data["items"]
                ) == 1

                assert first["items"][0]["id"] != (
                    second_page_data["items"][0]["id"]
                )

                success("Recording pagination")

                # ==================================
                # TEST 10: INVALID PAGINATION
                # ==================================

                response = client.get(
                    upload_url,
                    params={"limit": 500}
                )

                assert response.status_code == 422

                success("Invalid pagination rejected")

                # ==================================
                # TEST 11: MISSING PROJECT
                # ==================================

                before = set(upload_dir.iterdir())

                response = client.post(
                    f"{API}/projects/nonexistent/recordings",
                    files={
                        "file": (
                            "test.wav",
                            audio_bytes,
                            "audio/wav"
                        )
                    }
                )

                assert response.status_code == 404

                assert set(upload_dir.iterdir()) == before

                success("Missing project rejected")

                # ==================================
                # TEST 12: MISSING RECORDING
                # ==================================

                response = client.get(
                    f"{API}/recordings/nonexistent"
                )

                assert response.status_code == 404

                success("Missing recording rejected")

                # ==================================
                # TEST 13: MISSING UPLOAD FILE
                # ==================================

                response = client.post(
                    upload_url,
                    data={
                        "recording_mode": "solo"
                    }
                )

                assert response.status_code == 422

                success("Missing upload file rejected")

                # ==================================
                # TEST 14: INVALID RECORDING MODE
                # ==================================

                response = client.post(
                    upload_url,
                    files={
                        "file": (
                            "test.wav",
                            audio_bytes,
                            "audio/wav"
                        )
                    },
                    data={
                        "recording_mode": "invalid"
                    }
                )

                assert response.status_code == 422

                success("Invalid recording mode rejected")

                # ==================================
                # TEST 15: UNSUPPORTED EXTENSION
                # ==================================

                response = client.post(
                    upload_url,
                    files={
                        "file": (
                            "test.exe",
                            audio_bytes,
                            "application/octet-stream"
                        )
                    }
                )

                assert response.status_code == 400

                success("Unsupported extension rejected")

                # ==================================
                # TEST 16: INVALID AUDIO CONTENT
                # ==================================

                response = client.post(
                    upload_url,
                    files={
                        "file": (
                            "fake.wav",
                            b"Not valid audio",
                            "audio/wav"
                        )
                    }
                )

                assert response.status_code == 400

                assert set(upload_dir.iterdir()) == before

                success("Invalid audio cleaned")

                # ==================================
                # TEST 17: EMPTY UPLOAD
                # ==================================

                response = client.post(
                    upload_url,
                    files={
                        "file": (
                            "empty.wav",
                            b"",
                            "audio/wav"
                        )
                    }
                )

                assert response.status_code == 400

                assert set(upload_dir.iterdir()) == before

                success("Empty upload cleaned")

                # ==================================
                # TEST 18: OVERSIZED UPLOAD
                # ==================================

                oversized = b"x" * (
                    1024 * 1024 + 1
                )

                response = client.post(
                    upload_url,
                    files={
                        "file": (
                            "large.wav",
                            oversized,
                            "audio/wav"
                        )
                    }
                )

                assert response.status_code == 400

                assert set(upload_dir.iterdir()) == before

                success("Oversized upload cleaned")

                # ==================================
                # TEST 19: PROJECT ISOLATION
                # ==================================

                response = client.post(
                    f"{API}/projects",
                    json={
                        "name": "Another Project"
                    }
                )

                assert response.status_code == 201

                another_project_id = (
                    response.json()["data"]["id"]
                )

                response = client.get(
                    f"{API}/projects/"
                    f"{another_project_id}/recordings"
                )

                assert response.status_code == 200

                assert response.json()["data"]["total"] == 0

                success("Project recording isolation")

                # ==================================
                # TEST 20: DATABASE CONSISTENCY
                # ==================================

                with uow_factory() as uow:

                    total = (
                        uow.recordings.count_by_project(
                            project_id
                        )
                    )

                    assert total == 2

                    saved = uow.recordings.require(
                        recording_id
                    )

                    assert Path(
                        saved.original_path
                    ).is_file()

                assert len(
                    list(upload_dir.iterdir())
                ) == 2

                success("Database and storage consistency")

                # ==================================
                # TEST 21: PROTECTED PROJECT DELETION
                # ==================================

                response = client.delete(project_url)

                assert response.status_code == 409

                assert set(upload_dir.iterdir()) == before

                success("Project with recordings protected")

                # ==================================
                # TEST 22: MISSING PHYSICAL FILE
                # ==================================

                stored_file = storage.get_file_path(
                    recording_id
                )

                stored_file.unlink()

                response = client.get(
                    f"{recording_url}/download"
                )

                assert response.status_code == 404

                success("Missing physical file handled")

                # ==================================
                # TEST 23: ERROR RESPONSE CONTRACT
                # ==================================

                response = client.get(
                    f"{API}/recordings/nonexistent"
                )

                body = response.json()

                assert body["success"] is False

                assert body["error_code"] == "NOT_FOUND"

                assert "message" in body

                success("Consistent error response")

    finally:

        engine.dispose()

    print("\n" + "=" * 50)

    print(
        f"Recording API tests passed: {passed}/23"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
