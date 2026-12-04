
from unittest.mock import patch

from fastapi.testclient import TestClient

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.db.base import Base
from app.db.unit_of_work import UnitOfWork


def main():

    # =============================================
    # TEST DATABASE CONFIGURATION
    # =============================================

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

    prefix = "/api/v1/projects"

    passed = 0

    def success(message):
        nonlocal passed
        passed += 1
        print(f"PASS: {message}")

    try:

        with patch(
            "app.api.routes.projects.UnitOfWork",
            side_effect=lambda: UnitOfWork(TestSession)
        ):

            with TestClient(app) as client:

                # =================================
                # TEST 1: CREATE PROJECT
                # =================================

                response = client.post(
                    prefix,
                    json={
                        "name": "Mohanam Practice",
                        "description": "Test project"
                    }
                )

                assert response.status_code == 201, response.text

                project = response.json()["data"]

                project_id = project["id"]

                assert project["name"] == "Mohanam Practice"
                assert project["description"] == "Test project"
                assert project["created_at"] is not None

                success("Project creation")

                # =================================
                # TEST 2: RETRIEVE PROJECT
                # =================================

                response = client.get(
                    f"{prefix}/{project_id}"
                )

                assert response.status_code == 200

                assert response.json()["data"]["id"] == project_id

                success("Project retrieval")

                # =================================
                # TEST 3: LIST PROJECTS
                # =================================

                response = client.get(prefix)

                assert response.status_code == 200

                data = response.json()["data"]

                assert data["total"] == 1
                assert len(data["items"]) == 1

                success("Project listing")

                # =================================
                # TEST 4: RENAME PROJECT
                # =================================

                response = client.patch(
                    f"{prefix}/{project_id}",
                    json={
                        "name": "Carnatic Practice"
                    }
                )

                assert response.status_code == 200

                data = response.json()["data"]

                assert data["name"] == "Carnatic Practice"
                assert data["description"] == "Test project"

                success("Project rename")

                # =================================
                # TEST 5: PARTIAL UPDATE
                # =================================

                response = client.patch(
                    f"{prefix}/{project_id}",
                    json={
                        "description": "Updated description"
                    }
                )

                assert response.status_code == 200

                data = response.json()["data"]

                assert data["name"] == "Carnatic Practice"

                assert data["description"] == (
                    "Updated description"
                )

                success("Partial update")

                # =================================
                # TEST 6: CLEAR DESCRIPTION
                # =================================

                response = client.patch(
                    f"{prefix}/{project_id}",
                    json={
                        "description": None
                    }
                )

                assert response.status_code == 200

                assert response.json()["data"]["description"] is None

                success("Nullable description")

                # =================================
                # TEST 7: INVALID NAME
                # =================================

                response = client.post(
                    prefix,
                    json={
                        "name": "   "
                    }
                )

                assert response.status_code == 422

                success("Invalid project name rejected")

                # =================================
                # TEST 8: UNEXPECTED FIELDS
                # =================================

                response = client.post(
                    prefix,
                    json={
                        "name": "Test",
                        "id": "custom_id"
                    }
                )

                assert response.status_code == 422

                success("Unexpected fields rejected")

                # =================================
                # TEST 9: NULL NAME
                # =================================

                response = client.patch(
                    f"{prefix}/{project_id}",
                    json={
                        "name": None
                    }
                )

                assert response.status_code == 400

                success("Null project name rejected")

                # =================================
                # TEST 10: EMPTY UPDATE
                # =================================

                response = client.patch(
                    f"{prefix}/{project_id}",
                    json={}
                )

                assert response.status_code == 400

                success("Empty update rejected")

                # =================================
                # TEST 11: MISSING PROJECT
                # =================================

                response = client.get(
                    f"{prefix}/nonexistent"
                )

                assert response.status_code == 404

                success("Missing project handling")

                # =================================
                # TEST 12: MULTIPLE PROJECTS
                # =================================

                response = client.post(
                    prefix,
                    json={
                        "name": "Kalyani Practice"
                    }
                )

                assert response.status_code == 201

                second_project_id = (
                    response.json()["data"]["id"]
                )

                assert second_project_id != project_id

                success("Multiple project creation")

                # =================================
                # TEST 13: PAGINATION
                # =================================

                response = client.get(
                    prefix,
                    params={
                        "offset": 0,
                        "limit": 1
                    }
                )

                assert response.status_code == 200

                data = response.json()["data"]

                assert data["total"] == 2
                assert len(data["items"]) == 1

                first_page_id = data["items"][0]["id"]

                response = client.get(
                    prefix,
                    params={
                        "offset": 1,
                        "limit": 1
                    }
                )

                assert response.status_code == 200

                second_page_id = (
                    response.json()["data"]["items"][0]["id"]
                )

                assert first_page_id != second_page_id

                success("Pagination")

                # =================================
                # TEST 14: INVALID PAGINATION
                # =================================

                response = client.get(
                    prefix,
                    params={
                        "limit": 500
                    }
                )

                assert response.status_code == 422

                success("Invalid pagination rejected")

                # =================================
                # TEST 15: UPDATE MISSING PROJECT
                # =================================

                response = client.patch(
                    f"{prefix}/nonexistent",
                    json={
                        "name": "Updated"
                    }
                )

                assert response.status_code == 404

                success("Missing project update rejected")

                # =================================
                # TEST 16: DATABASE PERSISTENCE
                # =================================

                with TestSession() as db:

                    from app.models import Project

                    stored_project = db.get(
                        Project,
                        project_id
                    )

                    assert stored_project is not None

                    assert stored_project.name == (
                        "Carnatic Practice"
                    )

                    assert stored_project.description is None

                success("Database persistence verified")

                # =================================
                # TEST 17: PROTECTED DELETION
                # =================================

                with UnitOfWork(TestSession) as uow:

                    recording = uow.recordings.create_recording(
                        project_id=project_id,
                        original_filename="test.wav",
                        original_path="test/test.wav",
                        recording_mode="solo"
                    )

                    recording_id = recording.id

                response = client.delete(
                    f"{prefix}/{project_id}"
                )

                assert response.status_code == 409

                with UnitOfWork(TestSession) as uow:

                    assert uow.projects.get(project_id) is not None

                    assert uow.recordings.get(recording_id) is not None

                    uow.recordings.delete(recording_id)

                success("Project with recordings protected")

                # =================================
                # TEST 18: DELETE PROJECT
                # =================================

                response = client.delete(
                    f"{prefix}/{project_id}"
                )

                assert response.status_code == 204
                assert response.content == b""

                success("Project deletion")

                # =================================
                # TEST 19: VERIFY DELETION
                # =================================

                response = client.get(
                    f"{prefix}/{project_id}"
                )

                assert response.status_code == 404

                response = client.get(prefix)

                assert response.json()["data"]["total"] == 1

                success("Project deletion verified")

                # =================================
                # TEST 20: FINAL CLEANUP
                # =================================

                response = client.delete(
                    f"{prefix}/{second_project_id}"
                )

                assert response.status_code == 204

                response = client.get(prefix)

                assert response.json()["data"]["total"] == 0

                success("Final database cleanup")

    finally:

        engine.dispose()

    print("\n" + "=" * 50)
    print(f"Project API tests passed: {passed}/20")
    print("=" * 50)


if __name__ == "__main__":
    main()
