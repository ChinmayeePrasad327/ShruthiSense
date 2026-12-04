
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import soundfile as sf

from app.core.stem_mixer import mix_stems

from app.core.audio_transform import (
    transform_audio
)

from app.services.audio_export_service import (
    AudioExportService
)


PROJECT_ROOT = (
    Path(__file__).resolve().parents[3]
)

STUDIO_STORAGE = (
    PROJECT_ROOT / "storage" / "studio"
)


class StudioService:

    def __init__(self):

        self.export_service = (
            AudioExportService()
        )

    def render(
        self,
        vocal_path,
        accompaniment_path,
        vocal_gain=1.0,
        accompaniment_gain=1.0,
        mute_vocals=False,
        mute_accompaniment=False,
        semitones=0.0,
        tempo=1.0,
        audio_format="wav"
    ):

        start = perf_counter()

        job_id = uuid4().hex

        # Stage 1: Load stems

        vocals, vocal_sr = sf.read(
            vocal_path,
            dtype="float32",
            always_2d=True
        )

        accompaniment, accompaniment_sr = sf.read(
            accompaniment_path,
            dtype="float32",
            always_2d=True
        )

        if vocal_sr != accompaniment_sr:

            raise ValueError(
                "Stem sample rates must match."
            )

        sr = vocal_sr

        load_time = (
            perf_counter() - start
        )

        # Stage 2: Mix stems

        mixing_start = perf_counter()

        mixed = mix_stems(
            vocals,
            accompaniment,
            sr,
            vocal_gain=vocal_gain,
            accompaniment_gain=accompaniment_gain,
            mute_vocals=mute_vocals,
            mute_accompaniment=mute_accompaniment
        )

        mixing_time = (
            perf_counter() - mixing_start
        )

        # Stage 3: Apply pitch and tempo

        transform_start = perf_counter()

        transformed = transform_audio(
            mixed["waveform"],
            sr,
            semitones=semitones,
            tempo=tempo
        )

        transform_time = (
            perf_counter() - transform_start
        )

        # Stage 4: Export audio

        export_start = perf_counter()

        output_path = (
            STUDIO_STORAGE
            / job_id
            / "rendered_audio"
        )

        exported = self.export_service.export(
            transformed["waveform"],
            sr,
            output_path,
            audio_format=audio_format
        )

        export_time = (
            perf_counter() - export_start
        )

        # Exclude waveform arrays from metadata.

        mixing_metadata = {
            key: value
            for key, value in mixed.items()
            if key != "waveform"
        }

        transformation_metadata = {
            key: value
            for key, value in transformed.items()
            if key != "waveform"
        }

        return {
            "status": "success",

            "job_id": job_id,

            "mixing": mixing_metadata,

            "transformation":
                transformation_metadata,

            "export": exported,

            "timings": {
                "loading_seconds": load_time,

                "mixing_seconds": mixing_time,

                "transformation_seconds":
                    transform_time,

                "export_seconds": export_time,

                "total_seconds":
                    perf_counter() - start
            }
        }
