
from time import perf_counter

import numpy as np

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch

from app.core.pitch_contour import (
    analyze_pitch_contour
)

from app.core.gamaka_features import (
    extract_gamaka_features
)

from app.core.serialization import to_json_safe

from app.services.raga_service import RagaService
from app.services.music_service import MusicService

from app.music.evidence_fusion import (
    aggregate_evidence
)


class AudioAnalysisService:

    def __init__(
        self,
        predictor=None,
        music_service=None
    ):

        self.predictor = (
            predictor
            if predictor is not None
            else RagaService().predictor
        )

        self.music_service = (
            music_service
            if music_service is not None
            else MusicService()
        )

    def analyze_audio(
        self,
        file_path,
        tonic_frequency,
        target_raga=None,
        top_k=5,
        fmin=100,
        fmax=800,
        include_contour=True
    ):

        tonic_frequency = float(tonic_frequency)

        if (
            not np.isfinite(tonic_frequency)
            or tonic_frequency <= 0
        ):
            raise ValueError(
                "Tonic must be positive and finite."
            )

        if not 0 < fmin < fmax:
            raise ValueError(
                "Invalid pitch detection range."
            )

        if not 1 <= top_k <= 40:
            raise ValueError(
                "top_k must be between 1 and 40."
            )

        timings = {}
        warnings = []

        total_start = perf_counter()

        # Stage 1: Audio decoding

        start = perf_counter()

        audio = load_audio(file_path)

        timings["audio_loading_seconds"] = (
            perf_counter() - start
        )

        # Stage 2: Preprocessing

        start = perf_counter()

        processed = preprocess_audio(
            audio["waveform"],
            audio["sample_rate"]
        )

        timings["preprocessing_seconds"] = (
            perf_counter() - start
        )

        # Stage 3: Shared pitch extraction

        start = perf_counter()

        pitch = detect_pitch(
            processed["waveform"],
            processed["sample_rate"],
            fmin=fmin,
            fmax=fmax,
            start_time=processed["start_time"]
        )

        timings["pitch_detection_seconds"] = (
            perf_counter() - start
        )

        frequencies = pitch["frequencies"]
        timestamps = pitch["timestamps"]

        valid = (
            np.isfinite(frequencies)
            & (frequencies > 0)
        )

        if not np.any(valid):
            raise ValueError(
                "No usable pitch detected."
            )

        # Stage 4: Statistical ML inference

        start = perf_counter()

        ml_result = self.predictor.predict_from_pitch(
            frequencies,
            timestamps,
            tonic_frequency,
            top_k=top_k
        )

        timings["ml_inference_seconds"] = (
            perf_counter() - start
        )

        # Stage 5: Carnatic musical analysis

        start = perf_counter()

        music_result = self.music_service.analyze(
            frequencies=frequencies,
            timestamps=timestamps,
            tonic=tonic_frequency,
            target_raga=target_raga
        )

        timings["music_analysis_seconds"] = (
            perf_counter() - start
        )

        # Stage 6: Continuous movement analysis

        start = perf_counter()

        contour = analyze_pitch_contour(
            frequencies,
            timestamps,
            tonic_frequency
        )

        gamaka_result = extract_gamaka_features(
            contour
        )

        timings["movement_analysis_seconds"] = (
            perf_counter() - start
        )

        # Stage 7: Evidence aggregation

        start = perf_counter()

        fusion = aggregate_evidence(
            ml_result["predictions"],
            music_result["scale_analysis"]
        )

        timings["evidence_fusion_seconds"] = (
            perf_counter() - start
        )

        # Stage 8: Collect warnings

        warnings.extend(
            ml_result.get("warnings", [])
        )

        warnings.extend(
            music_result.get("warnings", [])
        )

        if processed["processed_duration"] < 30:

            warnings.append(
                "Short recording. Statistical raga "
                "predictions may be unreliable."
            )

        if fusion["status"] == "engine_disagreement":

            warnings.append(
                "Statistical and musical engines "
                "favor different ragas."
            )

        if fusion["status"] == "knowledge_base_incomplete":

            warnings.append(
                "The leading ML candidate is not "
                "covered by the musical knowledge base."
            )

        warnings.append(
            "Uploaded-audio classification accuracy "
            "has not yet been independently validated."
        )

        # Stage 9: Construct response

        result = {
            "status": "success",

            "mode": music_result["mode"],

            "audio": {
                "original_duration":
                    processed["original_duration"],

                "processed_duration":
                    processed["processed_duration"],

                "sample_rate":
                    processed["sample_rate"],

                "removed_duration":
                    processed["removed_duration"]
            },

            "tonic": {
                "frequency": tonic_frequency,
                "method": "manual"
            },

            "pitch": {
                "total_frames":
                    pitch["total_frames"],

                "voiced_frames":
                    pitch["voiced_frames"],

                "voiced_percentage":
                    pitch["voiced_percentage"],

                "median_frequency":
                    float(np.median(frequencies[valid])),

                "minimum_frequency":
                    float(np.min(frequencies[valid])),

                "maximum_frequency":
                    float(np.max(frequencies[valid])),

                "fmin": fmin,
                "fmax": fmax
            },

            "raga_analysis": {
                "statistical": ml_result,

                "musical":
                    music_result["scale_analysis"],

                "evidence": fusion
            },

            "swara_analysis": {
                "conservative":
                    music_result["conservative_analysis"],

                "melodic":
                    music_result["melodic_analysis"]
            },

            "practice_analysis":
                music_result["sequence_analysis"],

            "movement_analysis":
                gamaka_result,

            "warnings":
                list(dict.fromkeys(warnings))
        }

        if include_contour:

            result["pitch_contour"] = {
                "timestamps": timestamps,

                "frequencies": frequencies,

                "voiced_probability":
                    pitch["voiced_probability"],

                "raw_cents":
                    contour["raw_cents"],

                "smoothed_cents":
                    contour["smoothed_cents"],

                "velocity":
                    contour["velocity"],

                "acceleration":
                    contour["acceleration"]
            }

        start = perf_counter()

        result = to_json_safe(result)

        timings["serialization_seconds"] = (
            perf_counter() - start
        )

        timings["total_seconds"] = (
            perf_counter() - total_start
        )

        result["timings"] = {
            key: round(value, 4)
            for key, value in timings.items()
        }

        return result
