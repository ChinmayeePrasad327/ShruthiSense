
from fastapi.testclient import TestClient

from pydantic import ValidationError

from app.main import app

from app.schemas.project import (
    ProjectCreate,
    ProjectUpdate
)


def main():

    with TestClient(app) as client:

        # Test 1: Root endpoint

        response = client.get("/")

        assert response.status_code == 200

        assert (
            response.json()["application"]
            == "ShrutiSense"
        )

        print("PASS: Application root")

        # Test 2: Health endpoint

        response = client.get("/health")

        assert response.status_code == 200

        assert (
            response.json()["database"]
            == "connected"
        )

        print("PASS: Database health check")

        # Test 3: API versioning

        response = client.get("/api/v1/")

        assert response.status_code == 200

        assert (
            response.json()["api_version"]
            == "v1"
        )

        print("PASS: Versioned API routing")

        # Test 4: Swagger UI

        response = client.get("/docs")

        assert response.status_code == 200

        print("PASS: Swagger documentation")

        # Test 5: OpenAPI schema

        response = client.get(
            "/openapi.json"
        )

        assert response.status_code == 200

        schema = response.json()

        assert "/health" in schema["paths"]

        print("PASS: OpenAPI generation")

        # Test 6: Unknown endpoint

        response = client.get(
            "/nonexistent"
        )

        assert response.status_code == 404

        print("PASS: Unknown route handling")

        # Test 7: CORS

        response = client.options(

            "/health",

            headers={

                "Origin":
                    "http://localhost:5173",

                "Access-Control-Request-Method":
                    "GET"
            }
        )

        assert response.status_code == 200

        assert response.headers.get(
            "access-control-allow-origin"
        ) == "http://localhost:5173"

        print("PASS: Frontend CORS configuration")

    # Test 8: Valid project schema

    project = ProjectCreate(
        name="  Mohanam Practice  "
    )

    assert project.name == "Mohanam Practice"

    print("PASS: Project schema normalization")

    # Test 9: Invalid project name

    try:

        ProjectCreate(name="   ")

    except ValidationError:

        print("PASS: Empty project name rejected")

    else:

        raise AssertionError(
            "Empty project name accepted"
        )

    # Test 10: Unexpected input fields

    try:

        ProjectCreate(
            name="Practice",
            id="unauthorized_id"
        )

    except ValidationError:

        print("PASS: Unexpected fields rejected")

    else:

        raise AssertionError(
            "Unexpected field accepted"
        )

    # Test 11: Partial update schema

    update = ProjectUpdate(
        description="Updated description"
    )

    assert update.model_dump(
        exclude_unset=True
    ) == {
        "description": "Updated description"
    }

    print("PASS: Partial update schema")

    print(
        "\nAll API foundation tests passed."
    )


if __name__ == "__main__":
    main()
