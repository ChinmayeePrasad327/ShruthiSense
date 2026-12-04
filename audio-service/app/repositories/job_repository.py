
import math

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models import ProcessingJob

from app.models.entities import utc_now

from app.repositories.base_repository import (
    BaseRepository
)


class JobConflictError(RuntimeError):
    pass


class JobRepository(
    BaseRepository[ProcessingJob]
):

    TRANSITIONS = {

        "queued": {
            "running",
            "cancelled"
        },

        "running": {
            "awaiting_tonic_confirmation",
            "completed",
            "failed",
            "cancelled"
        },

        "awaiting_tonic_confirmation": {
            "running",
            "failed",
            "cancelled"
        },

        "completed": set(),

        "failed": set(),

        "cancelled": set()
    }

    TERMINAL_STATES = {
        "completed",
        "failed",
        "cancelled"
    }

    def __init__(self, db: Session):

        super().__init__(
            db,
            ProcessingJob
        )

    def create_job(
        self,
        recording_id: str,
        job_type: str,
        parameters: dict | None = None
    ):

        return self.create(
            recording_id=recording_id,
            job_type=job_type,
            status="queued",
            progress=0.0,
            parameters=parameters or {}
        )

    def transition(
        self,
        job_id: str,
        new_status: str,
        progress: float | None = None,
        stage: str | None = None,
        result: dict | None = None,
        error_message: str | None = None
    ):

        job = self.require(job_id)

        self.db.refresh(job)

        old_status = job.status

        old_progress = job.progress

        allowed = self.TRANSITIONS[
            old_status
        ]

        if new_status not in allowed:

            raise ValueError(
                f"Invalid transition: "
                f"{old_status} -> {new_status}"
            )

        values = {
            "status": new_status
        }

        if progress is not None:

            progress = float(progress)

            if (
                not math.isfinite(progress)
                or not 0 <= progress <= 100
            ):

                raise ValueError(
                    "Progress must be finite "
                    "and between 0 and 100."
                )

            if progress < old_progress:

                raise ValueError(
                    "Progress cannot decrease."
                )

            values["progress"] = progress

        if stage is not None:

            values["current_stage"] = stage

        if result is not None:

            values["result"] = result

        if error_message is not None:

            values["error_message"] = (
                error_message
            )

        if (
            new_status == "running"
            and job.started_at is None
        ):

            values["started_at"] = utc_now()

        if new_status in self.TERMINAL_STATES:

            values["completed_at"] = utc_now()

        if new_status == "completed":

            values["progress"] = 100.0

            values["current_stage"] = "completed"

        if new_status == "failed":

            if not error_message:

                raise ValueError(
                    "Failed jobs require "
                    "an error message."
                )

        statement = (
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                ProcessingJob.status == old_status,
                ProcessingJob.progress == old_progress
            )
            .values(**values)
            .execution_options(
                synchronize_session=False
            )
        )

        response = self.db.execute(statement)

        if response.rowcount != 1:

            raise JobConflictError(
                "Job changed concurrently."
            )

        self.db.flush()

        self.db.refresh(job)

        return job

    def update_progress(
        self,
        job_id: str,
        progress: float,
        stage: str
    ):

        job = self.require(job_id)

        self.db.refresh(job)

        if job.status != "running":

            raise ValueError(
                "Only running jobs can "
                "update progress."
            )

        progress = float(progress)

        if (
            not math.isfinite(progress)
            or not job.progress <= progress <= 100
        ):

            raise ValueError(
                "Invalid progress update."
            )

        statement = (
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                ProcessingJob.status == "running",
                ProcessingJob.progress == job.progress
            )
            .values(
                progress=progress,
                current_stage=stage
            )
            .execution_options(
                synchronize_session=False
            )
        )

        response = self.db.execute(statement)

        if response.rowcount != 1:

            raise JobConflictError(
                "Job changed concurrently."
            )

        self.db.flush()
        self.db.refresh(job)

        return job

    def list_by_recording(
        self,
        recording_id: str
    ):

        statement = (
            select(ProcessingJob)
            .where(
                ProcessingJob.recording_id
                == recording_id
            )
            .order_by(
                ProcessingJob.created_at.desc(),
                ProcessingJob.id.desc()
            )
        )

        return list(
            self.db.scalars(statement).all()
        )
