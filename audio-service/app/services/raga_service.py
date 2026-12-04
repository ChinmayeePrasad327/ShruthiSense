
import time
import numpy as np

from app.core.audio_loader import load_audio

from app.core.preprocessing import (
    preprocess_audio
)

from app.core.pitch_detector import (
    detect_pitch
)

from app.ml.raga_predictor import RagaPredictor


class RagaService:

    def __init__(self, predictor=None):

        self.predictor = (
            predictor
            if predictor is not None
            else RagaPredictor()
        )


    def analyze_audio(
        self,
        file_path,
        tonic_frequency,
        top_k=5
    ):

        if (
            not np.isfinite(tonic_frequency)
            or tonic_frequency <= 0
        ):
            raise ValueError(
                "A valid tonic frequency is required"
            )

        start_time = time.perf_counter()

        timings = {}

        # Stage 1: Audio decoding

        stage_start = time.perf_counter()

        audio = load_audio(file_path)

        timings["audio_loading_seconds"] = (
            time.perf_counter() - stage_start
        )

        # Stage 2: Audio preprocessing

        stage_start = time.perf_counter()

        processed = preprocess_audio(
            audio["waveform"],
            audio["sample_rate"]
        )

        timings["preprocessing_seconds"] = (
            time.perf_counter() - stage_start
        )

        # Stage 3: Fundamental frequency estimation

        stage_start = time.perf_counter()

        pitch = detect_pitch(
            processed["waveform"],
            processed["sample_rate"],
            start_time=processed["start_time"]
        )

        timings["pitch_detection_seconds"] = (
            time.perf_counter() - stage_start
        )

        frequencies = np.asarray(
            pitch["frequencies"],
            dtype=float
        ).copy()

        timestamps = np.asarray(
            pitch["timestamps"],
            dtype=float
        )

        voiced = np.asarray(
            pitch["voiced_flag"],
            dtype=bool
        )

        # Ignore unvoiced frames

        frequencies[~voiced] = np.nan

        valid = (
            np.isfinite(frequencies)
            & (frequencies > 0)
        )

        if not np.any(valid):
            raise ValueError(
                "No usable melodic pitch detected"
            )

        # Stage 4: Feature extraction and inference

        stage_start = time.perf_counter()

        result = self.predictor.predict_from_pitch(
            frequencies,
            timestamps,
            tonic_frequency,
            top_k=top_k
        )

        timings["feature_inference_seconds"] = (
            time.perf_counter() - stage_start
        )

        warnings = list(result["warnings"])

        # Initial exploratory quality checks

        if processed["processed_duration"] < 20:

            warnings.append(
                "Short recording. Raga prediction "
                "may be unreliable."
            )

        warnings.append(
            "Model trained on precomputed pitch "
            "contours. Uploaded-audio accuracy "
            "has not yet been independently validated."
        )

        timings["total_seconds"] = (
            time.perf_counter() - start_time
        )

        return {
            "audio": {
                "original_duration":
                    float(audio["duration"]),
                "processed_duration":
                    float(processed["processed_duration"]),
                "sample_rate":
                    int(processed["sample_rate"])
            },

            "pitch": {
                "total_frames":
                    int(len(frequencies)),
                "voiced_frames":
                    int(valid.sum()),
                "voiced_percentage":
                    float(valid.mean() * 100),
                "median_frequency":
                    float(np.median(frequencies[valid]))
            },

            "raga": result,

            "warnings": warnings,

            "timings": timings
        }
