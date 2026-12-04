
from fastapi import APIRouter, Query, Response, status

from app.db.unit_of_work import UnitOfWork

from app.schemas.common import (
    ApiResponse,
    PaginatedResponse
)

from app.schemas.project import (
    ProjectCreate,
    ProjectUpdate,
    ProjectResponse
)


router = APIRouter(
    prefix="/projects",
    tags=["Projects"]
)


# =====================================================
# CREATE PROJECT
# =====================================================

@router.post(
    "",
    response_model=ApiResponse[ProjectResponse],
    status_code=status.HTTP_201_CREATED
)
def create_project(payload: ProjectCreate):

    with UnitOfWork() as uow:

        project = uow.projects.create_project(
            name=payload.name,
            description=payload.description
        )

        result = ProjectResponse.model_validate(
            project
        )

    return ApiResponse(
        message="Project created successfully.",
        data=result
    )


# =====================================================
# LIST PROJECTS
# =====================================================

@router.get(
    "",
    response_model=ApiResponse[
        PaginatedResponse[ProjectResponse]
    ]
)
def list_projects(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100)
):

    with UnitOfWork() as uow:

        projects = uow.projects.list(
            offset=offset,
            limit=limit
        )

        total = uow.projects.count()

        items = [
            ProjectResponse.model_validate(project)
            for project in projects
        ]

    return ApiResponse(
        message="Projects retrieved successfully.",
        data=PaginatedResponse(
            items=items,
            total=total,
            offset=offset,
            limit=limit
        )
    )


# =====================================================
# GET PROJECT
# =====================================================

@router.get(
    "/{project_id}",
    response_model=ApiResponse[ProjectResponse]
)
def get_project(project_id: str):

    with UnitOfWork() as uow:

        project = uow.projects.require(
            project_id
        )

        result = ProjectResponse.model_validate(
            project
        )

    return ApiResponse(
        message="Project retrieved successfully.",
        data=result
    )


# =====================================================
# UPDATE PROJECT
# =====================================================

@router.patch(
    "/{project_id}",
    response_model=ApiResponse[ProjectResponse]
)
def update_project(
    project_id: str,
    payload: ProjectUpdate
):

    updates = payload.model_dump(
        exclude_unset=True
    )

    if not updates:
        raise ValueError(
            "No update fields provided."
        )

    if "name" in updates and updates["name"] is None:
        raise ValueError(
            "Project name cannot be null."
        )

    with UnitOfWork() as uow:

        project = uow.projects.require(
            project_id
        )

        if "name" in updates:

            project = uow.projects.rename(
                project_id,
                updates["name"]
            )

        if "description" in updates:

            project.description = updates[
                "description"
            ]

        uow.db.flush()
        uow.db.refresh(project)

        result = ProjectResponse.model_validate(
            project
        )

    return ApiResponse(
        message="Project updated successfully.",
        data=result
    )


# =====================================================
# DELETE PROJECT
# =====================================================

@router.delete(
    "/{project_id}",
    status_code=status.HTTP_204_NO_CONTENT
)
def delete_project(project_id: str):

    with UnitOfWork() as uow:

        project = uow.projects.require(
            project_id
        )

        # Prevent accidental deletion of projects
        # containing recordings until asset cleanup
        # is implemented.

        if project.recordings:

            from fastapi import HTTPException

            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Cannot delete a project containing "
                    "recordings. Remove its recordings first."
                )
            )

        uow.projects.delete(project_id)

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )
