
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from app.services.audio_analysis_service import AudioAnalysisService
from app.services.separation_service import SeparationService

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch
from app.core.automatic_tonic import estimate_tonic_candidates
from app.core.serialization import to_json_safe


class ProcessingService:

    SUPPORTED_MODES = {"solo", "accompanied"}

    def __init__(self):

        self.analysis_service = AudioAnalysisService()

        self.separation_service = SeparationService(
            model_name="htdemucs",
            device="cpu"
        )

    def validate_input(self, file_path, recording_mode):

        path = Path(file_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        if recording_mode not in self.SUPPORTED_MODES:
            raise ValueError(
                "Recording mode must be "
                "'solo' or 'accompanied'."
            )

        return path

    def prepare_analysis(
        self,
        file_path,
        recording_mode="solo"
    ):

        start = perf_counter()

        original_path = self.validate_input(
            file_path,
            recording_mode
        )

        preparation_id = uuid4().hex

        analysis_path = original_path
        separation_result = None

        # Stage 1: Selective source separation

        if recording_mode == "accompanied":

            separation_result = (
                self.separation_service.separate(
                    original_path
                )
            )

            analysis_path = Path(
                separation_result["stems"]["vocals"]["path"]
            )

        # Stage 2: Load audio

        audio = load_audio(analysis_path)

        # Stage 3: Preprocess audio

        processed = preprocess_audio(
            audio["waveform"],
            audio["sample_rate"]
        )

        # Stage 4: Extract pitch

        pitch = detect_pitch(
            processed["waveform"],
            processed["sample_rate"],
            fmin=100,
            fmax=800,
            start_time=processed["start_time"]
        )

        # Stage 5: Estimate tonic candidates

        tonic_candidates = estimate_tonic_candidates(
            pitch["frequencies"],
            pitch["voiced_probability"]
        )

        # Stage 6: Wait for user confirmation

        return to_json_safe({

            "status": "awaiting_tonic_confirmation",

            "preparation_id": preparation_id,

            "recording_mode": recording_mode,

            "original_path": str(original_path),

            "analysis_path": str(analysis_path),

            "separation_applied": (
                separation_result is not None
            ),

            "separation": separation_result,

            "tonic_candidates": tonic_candidates,

            "audio": {
                "duration": audio["duration"],
                "sample_rate": audio["sample_rate"]
            },

            "preparation_seconds": (
                perf_counter() - start
            )
        })

    def complete_analysis(
        self,
        prepared,
        tonic_frequency,
        target_raga=None,
        top_k=5,
        include_contour=True
    ):

        start = perf_counter()

        # Validate workflow state

        if prepared.get("status") != (
            "awaiting_tonic_confirmation"
        ):
            raise ValueError(
                "Invalid preparation state."
            )

        # Validate confirmed tonic

        tonic_frequency = float(tonic_frequency)

        if (
            not np.isfinite(tonic_frequency)
            or tonic_frequency <= 0
        ):
            raise ValueError(
                "Tonic must be positive and finite."
            )

        analysis_path = Path(
            prepared["analysis_path"]
        )

        if not analysis_path.is_file():
            raise FileNotFoundError(analysis_path)

        # Execute existing musical intelligence engine

        result = self.analysis_service.analyze_audio(
            analysis_path,
            tonic_frequency=tonic_frequency,
            target_raga=target_raga,
            top_k=top_k,
            include_contour=include_contour
        )

        return to_json_safe({

            "status": "completed",

            "analysis_id": uuid4().hex,

            "preparation_id": prepared["preparation_id"],

            "recording_mode": prepared["recording_mode"],

            "original_path": prepared["original_path"],

            "analysis_path": str(analysis_path),

            "separation_applied": prepared[
                "separation_applied"
            ],

            "separation": prepared["separation"],

            "confirmed_tonic": tonic_frequency,

            "target_raga": target_raga,

            "analysis": result,

            "timings": {

                "preparation_seconds": prepared[
                    "preparation_seconds"
                ],

                "analysis_seconds": (
                    perf_counter() - start
                )
            }
        })
