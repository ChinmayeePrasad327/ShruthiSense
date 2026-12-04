
from sqlalchemy import (
    create_engine,
    event,
    select,
    func
)

from sqlalchemy.orm import sessionmaker

from app.db.base import Base

from app.db.unit_of_work import UnitOfWork

from app.models import (
    Project,
    Recording,
    ProcessingJob
)


def expect_error(
    exception_type,
    operation
):

    try:

        operation()

    except exception_type:

        return

    raise AssertionError(
        f"Expected {exception_type.__name__}"
    )


def main():

    engine = create_engine(
        "sqlite:///:memory:"
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(
        connection,
        record
    ):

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

    # Test 1: Atomic entity creation

    with UnitOfWork(TestSession) as uow:

        project = uow.projects.create_project(
            "Mohanam Practice"
        )

        recording = (
            uow.recordings.create_recording(
                project_id=project.id,
                original_filename="practice.wav",
                original_path="uploads/practice.wav",
                recording_mode="solo"
            )
        )

        job = uow.jobs.create_job(
            recording_id=recording.id,
            job_type="analysis"
        )

        project_id = project.id
        recording_id = recording.id
        job_id = job.id

    print("PASS: Atomic entity creation")

    # Test 2: Persistence across sessions

    with UnitOfWork(TestSession) as uow:

        assert uow.projects.require(
            project_id
        ).name == "Mohanam Practice"

        assert uow.jobs.require(
            job_id
        ).status == "queued"

    print("PASS: Cross-session persistence")

    # Test 3: Project rename and retrieval

    with UnitOfWork(TestSession) as uow:

        uow.projects.rename(
            project_id,
            "Carnatic Practice"
        )

        assert len(
            uow.recordings.list_by_project(
                project_id
            )
        ) == 1

    print("PASS: Project update and retrieval")

    # Test 4: Start processing

    with UnitOfWork(TestSession) as uow:

        job = uow.jobs.transition(
            job_id,
            "running",
            progress=10,
            stage="preprocessing"
        )

        assert job.started_at is not None

    print("PASS: Queued to running")

    # Test 5: Progress updates

    with UnitOfWork(TestSession) as uow:

        job = uow.jobs.update_progress(
            job_id,
            progress=45,
            stage="pitch_detection"
        )

        assert job.progress == 45

        expect_error(
            ValueError,
            lambda: uow.jobs.update_progress(
                job_id,
                progress=20,
                stage="invalid"
            )
        )

    print("PASS: Monotonic progress")

    # Test 6: Awaiting tonic confirmation

    with UnitOfWork(TestSession) as uow:

        job = uow.jobs.transition(
            job_id,
            "awaiting_tonic_confirmation",
            progress=60,
            stage="tonic_confirmation",
            result={
                "preparation_id": "test_preparation"
            }
        )

        assert job.status == (
            "awaiting_tonic_confirmation"
        )

    print("PASS: Tonic confirmation state")

    # Test 7: Resume analysis

    with UnitOfWork(TestSession) as uow:

        job = uow.jobs.transition(
            job_id,
            "running",
            progress=65,
            stage="musical_analysis"
        )

        assert job.status == "running"

    print("PASS: Resume after confirmation")

    # Test 8: Persist analysis and complete job

    with UnitOfWork(TestSession) as uow:

        analysis = uow.analyses.create(
            recording_id=recording_id,
            tonic_frequency=194.0,
            target_raga="Mōhanaṁ",
            result_path="analysis/result.json",
            summary={
                "practice_similarity": 84.62
            }
        )

        job = uow.jobs.transition(
            job_id,
            "completed",
            result={
                "analysis_id": analysis.id
            }
        )

        assert job.progress == 100

        assert job.completed_at is not None

    print("PASS: Analysis and job completion")

    # Test 9: Terminal state enforcement

    with UnitOfWork(TestSession) as uow:

        expect_error(
            ValueError,
            lambda: uow.jobs.transition(
                job_id,
                "running"
            )
        )

    print("PASS: Terminal state enforcement")

    # Test 10: Failed job handling

    with UnitOfWork(TestSession) as uow:

        failed_job = uow.jobs.create_job(
            recording_id,
            "separation"
        )

        uow.jobs.transition(
            failed_job.id,
            "running"
        )

        expect_error(
            ValueError,
            lambda: uow.jobs.transition(
                failed_job.id,
                "failed"
            )
        )

        failed_job = uow.jobs.transition(
            failed_job.id,
            "failed",
            error_message="Simulated error"
        )

        assert failed_job.error_message

    print("PASS: Failed job handling")

    # Test 11: Cancellation

    with UnitOfWork(TestSession) as uow:

        cancelled_job = uow.jobs.create_job(
            recording_id,
            "studio_export"
        )

        cancelled_job = uow.jobs.transition(
            cancelled_job.id,
            "cancelled"
        )

        assert cancelled_job.status == (
            "cancelled"
        )

    print("PASS: Job cancellation")

    # Test 12: Transaction rollback

    try:

        with UnitOfWork(TestSession) as uow:

            uow.projects.create_project(
                "Rollback Test"
            )

            raise RuntimeError(
                "Simulated transaction failure"
            )

    except RuntimeError:

        pass

    with UnitOfWork(TestSession) as uow:

        count = uow.db.scalar(
            select(func.count())
            .select_from(Project)
            .where(
                Project.name == "Rollback Test"
            )
        )

        assert count == 0

    print("PASS: Transaction rollback")

    # Test 13: Asset retrieval

    with UnitOfWork(TestSession) as uow:

        uow.stems.create(
            recording_id=recording_id,
            separation_job_id="test_separation",
            stem_type="vocals",
            file_path="stems/vocals.wav",
            sample_rate=44100,
            channels=2,
            duration=12.885
        )

        uow.exports.create(
            recording_id=recording_id,
            render_job_id="test_export",
            output_path="exports/output.wav",
            audio_format="wav",
            duration=12.885,
            size_bytes=100000,
            settings={
                "tempo": 1.0
            }
        )

        assert len(
            uow.analyses.list_by_recording(
                recording_id
            )
        ) == 1

        assert len(
            uow.stems.get_by_separation(
                recording_id,
                "test_separation"
            )
        ) == 1

        assert len(
            uow.exports.list_by_recording(
                recording_id
            )
        ) == 1

    print("PASS: Asset persistence and retrieval")

    # Test 14: Missing entities

    with UnitOfWork(TestSession) as uow:

        expect_error(
            LookupError,
            lambda: uow.projects.require(
                "nonexistent"
            )
        )

    print("PASS: Missing entity handling")

    # Test 15: Pagination validation

    with UnitOfWork(TestSession) as uow:

        expect_error(
            ValueError,
            lambda: uow.projects.list(
                limit=500
            )
        )

        assert len(
            uow.projects.list(
                offset=0,
                limit=1
            )
        ) == 1

    print("PASS: Pagination validation")

    engine.dispose()

    print(
        "\nAll repository tests passed."
    )


if __name__ == "__main__":
    main()
