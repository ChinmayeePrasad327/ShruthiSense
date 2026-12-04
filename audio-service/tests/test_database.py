
from sqlalchemy import (
    create_engine,
    event,
    select,
    inspect
)

from sqlalchemy.orm import Session

from sqlalchemy.exc import IntegrityError

from app.db.base import Base

from app.models import (
    Project,
    Recording,
    ProcessingJob,
    Analysis,
    AudioStem,
    StudioExport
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

    assert len(
        inspect(engine).get_table_names()
    ) == 6

    print("PASS: All six tables created")

    with Session(engine) as db:

        # Test 1: Create project

        project = Project(
            name="Mohanam Practice",
            description="Database integration test"
        )

        db.add(project)
        db.commit()

        assert project.id is not None

        print("PASS: Project creation")

        # Test 2: Create recording

        recording = Recording(
            project_id=project.id,
            original_filename="mohanam_test.mp4",
            original_path="samples/mohanam_test.mp4",
            recording_mode="solo",
            duration=12.885,
            sample_rate=44100,
            channels=2
        )

        db.add(recording)
        db.commit()

        recording_id = recording.id

        assert len(project.recordings) == 1

        print("PASS: Project-recording relationship")

        # Test 3: Processing job

        job = ProcessingJob(
            recording_id=recording_id,
            job_type="analysis",
            parameters={
                "recording_mode": "solo"
            }
        )

        db.add(job)
        db.commit()

        assert job.status == "queued"

        assert job.progress == 0

        print("PASS: Processing job creation")

        # Test 4: Update job

        job.status = "running"
        job.progress = 50
        job.current_stage = "pitch_detection"

        db.commit()

        assert job.progress == 50

        print("PASS: Job status update")

        # Test 5: Analysis

        analysis = Analysis(
            recording_id=recording_id,
            tonic_frequency=194.0,
            target_raga="Mōhanaṁ",
            result_path="analysis/result.json",
            summary={
                "practice_similarity": 84.62
            }
        )

        db.add(analysis)
        db.commit()

        assert len(recording.analyses) == 1

        print("PASS: Analysis persistence")

        # Test 6: Audio stem

        stem = AudioStem(
            recording_id=recording_id,
            separation_job_id="test_separation",
            stem_type="vocals",
            file_path="stems/vocals.wav",
            sample_rate=44100,
            channels=2,
            duration=12.885
        )

        db.add(stem)
        db.commit()

        assert len(recording.stems) == 1

        print("PASS: Audio stem persistence")

        # Test 7: Studio export

        export = StudioExport(
            recording_id=recording_id,
            render_job_id="test_render",
            output_path="exports/output.wav",
            audio_format="wav",
            duration=17.18,
            size_bytes=100000,
            settings={
                "semitones": 2,
                "tempo": 0.75
            }
        )

        db.add(export)
        db.commit()

        assert len(recording.exports) == 1

        print("PASS: Studio export persistence")

        # Test 8: Invalid progress

        job.progress = 150

        try:
            db.commit()

        except IntegrityError:

            db.rollback()

            print("PASS: Invalid progress rejected")

        else:
            raise AssertionError(
                "Invalid progress accepted"
            )

        # Test 9: Invalid tonic

        invalid_analysis = Analysis(
            recording_id=recording_id,
            tonic_frequency=-194,
            result_path="invalid.json"
        )

        db.add(invalid_analysis)

        try:
            db.commit()

        except IntegrityError:

            db.rollback()

            print("PASS: Invalid tonic rejected")

        else:
            raise AssertionError(
                "Invalid tonic accepted"
            )

        # Test 10: Invalid foreign key

        invalid_recording = Recording(
            project_id="missing_project",
            original_filename="invalid.wav",
            original_path="invalid.wav",
            recording_mode="solo"
        )

        db.add(invalid_recording)

        try:
            db.commit()

        except IntegrityError:

            db.rollback()

            print("PASS: Foreign key enforcement")

        else:
            raise AssertionError(
                "Invalid foreign key accepted"
            )

        # Test 11: Cascade deletion

        db.delete(project)

        db.commit()

        for model in [
            Project,
            Recording,
            ProcessingJob,
            Analysis,
            AudioStem,
            StudioExport
        ]:

            records = db.scalars(
                select(model)
            ).all()

            assert len(records) == 0

        print("PASS: Cascade deletion")

    engine.dispose()

    print("\nAll database tests passed.")


if __name__ == "__main__":
    main()
