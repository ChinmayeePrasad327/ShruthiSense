
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import (
    String,
    Integer,
    Float,
    Boolean,
    Text,
    DateTime,
    ForeignKey,
    JSON,
    CheckConstraint,
    UniqueConstraint
)

from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship
)

from app.db.base import Base


def generate_id():
    return uuid4().hex


def utc_now():
    return datetime.now(timezone.utc)


# =====================================
# PROJECT
# =====================================

class Project(Base):

    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=generate_id
    )

    name: Mapped[str] = mapped_column(
        String(150),
        nullable=False
    )

    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now
    )

    recordings: Mapped[list["Recording"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan"
    )


# =====================================
# RECORDING
# =====================================

class Recording(Base):

    __tablename__ = "recordings"

    __table_args__ = (
        CheckConstraint(
            "recording_mode IN ('solo', 'accompanied')",
            name="valid_recording_mode"
        ),
    )

    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=generate_id
    )

    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id"),
        nullable=False,
        index=True
    )

    original_filename: Mapped[str] = mapped_column(
        String(255)
    )

    original_path: Mapped[str] = mapped_column(
        Text
    )

    recording_mode: Mapped[str] = mapped_column(
        String(20),
        default="solo"
    )

    duration: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    sample_rate: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    channels: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    size_bytes: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now
    )

    project: Mapped["Project"] = relationship(
        back_populates="recordings"
    )

    jobs: Mapped[list["ProcessingJob"]] = relationship(
        back_populates="recording",
        cascade="all, delete-orphan"
    )

    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="recording",
        cascade="all, delete-orphan"
    )

    stems: Mapped[list["AudioStem"]] = relationship(
        back_populates="recording",
        cascade="all, delete-orphan"
    )

    exports: Mapped[list["StudioExport"]] = relationship(
        back_populates="recording",
        cascade="all, delete-orphan"
    )


# =====================================
# PROCESSING JOB
# =====================================

class ProcessingJob(Base):

    __tablename__ = "processing_jobs"

    __table_args__ = (
        CheckConstraint(
            "progress >= 0 AND progress <= 100",
            name="valid_job_progress"
        ),
        CheckConstraint(
            "status IN ("
            "'queued', 'running', "
            "'awaiting_tonic_confirmation', "
            "'completed', 'failed', 'cancelled')",
            name="valid_job_status"
        ),
    )

    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=generate_id
    )

    recording_id: Mapped[str] = mapped_column(
        ForeignKey("recordings.id"),
        index=True
    )

    job_type: Mapped[str] = mapped_column(
        String(50)
    )

    status: Mapped[str] = mapped_column(
        String(40),
        default="queued",
        index=True
    )

    progress: Mapped[float] = mapped_column(
        Float,
        default=0.0
    )

    current_stage: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    parameters: Mapped[dict] = mapped_column(
        JSON,
        default=dict
    )

    result: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )

    recording: Mapped["Recording"] = relationship(
        back_populates="jobs"
    )


# =====================================
# ANALYSIS
# =====================================

class Analysis(Base):

    __tablename__ = "analyses"

    __table_args__ = (
        CheckConstraint(
            "tonic_frequency > 0",
            name="positive_tonic"
        ),
    )

    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=generate_id
    )

    recording_id: Mapped[str] = mapped_column(
        ForeignKey("recordings.id"),
        index=True
    )

    preparation_id: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True
    )

    tonic_frequency: Mapped[float] = mapped_column(
        Float
    )

    tonic_method: Mapped[str] = mapped_column(
        String(40),
        default="user_confirmed"
    )

    target_raga: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True
    )

    predicted_raga: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True
    )

    prediction_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    separation_applied: Mapped[bool] = mapped_column(
        Boolean,
        default=False
    )

    result_path: Mapped[str] = mapped_column(
        Text
    )

    summary: Mapped[dict] = mapped_column(
        JSON,
        default=dict
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now
    )

    recording: Mapped["Recording"] = relationship(
        back_populates="analyses"
    )


# =====================================
# AUDIO STEM
# =====================================

class AudioStem(Base):

    __tablename__ = "audio_stems"

    __table_args__ = (
        UniqueConstraint(
            "recording_id",
            "separation_job_id",
            "stem_type",
            name="unique_separated_stem"
        ),
    )

    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=generate_id
    )

    recording_id: Mapped[str] = mapped_column(
        ForeignKey("recordings.id"),
        index=True
    )

    separation_job_id: Mapped[str] = mapped_column(
        String(32),
        index=True
    )

    stem_type: Mapped[str] = mapped_column(
        String(40)
    )

    file_path: Mapped[str] = mapped_column(
        Text
    )

    sample_rate: Mapped[int] = mapped_column(
        Integer
    )

    channels: Mapped[int] = mapped_column(
        Integer
    )

    duration: Mapped[float] = mapped_column(
        Float
    )

    model_name: Mapped[str] = mapped_column(
        String(100),
        default="htdemucs"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now
    )

    recording: Mapped["Recording"] = relationship(
        back_populates="stems"
    )


# =====================================
# STUDIO EXPORT
# =====================================

class StudioExport(Base):

    __tablename__ = "studio_exports"

    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=generate_id
    )

    recording_id: Mapped[str] = mapped_column(
        ForeignKey("recordings.id"),
        index=True
    )

    render_job_id: Mapped[str] = mapped_column(
        String(32),
        unique=True
    )

    output_path: Mapped[str] = mapped_column(
        Text
    )

    audio_format: Mapped[str] = mapped_column(
        String(20)
    )

    duration: Mapped[float] = mapped_column(
        Float
    )

    size_bytes: Mapped[int] = mapped_column(
        Integer
    )

    settings: Mapped[dict] = mapped_column(
        JSON,
        default=dict
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now
    )

    recording: Mapped["Recording"] = relationship(
        back_populates="exports"
    )
