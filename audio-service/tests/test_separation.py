
import argparse
import json

import numpy as np
import soundfile as sf

from app.services.separation_service import (
    SeparationService
)


def rms(signal):

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    return float(
        np.sqrt(np.mean(signal ** 2))
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("audio_path")

    parser.add_argument(
        "--device",
        default="cpu"
    )

    args = parser.parse_args()

    service = SeparationService(
        device=args.device
    )

    result = service.separate(
        args.audio_path
    )

    print("\n----- Source Separation -----")

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )

    original, original_sr = sf.read(
        result["prepared_audio"],
        always_2d=True
    )

    vocals, vocals_sr = sf.read(
        result["stems"]["vocals"]["path"],
        always_2d=True
    )

    accompaniment, accompaniment_sr = sf.read(
        result["stems"]["accompaniment"]["path"],
        always_2d=True
    )

    # Validate audio representations

    assert (
        original_sr
        == vocals_sr
        == accompaniment_sr
    ), "Sample rate mismatch."

    assert (
        original.shape
        == vocals.shape
        == accompaniment.shape
    ), "Audio shape mismatch."

    assert np.isfinite(vocals).all()
    assert np.isfinite(accompaniment).all()

    # Reconstruct the original mixture

    reconstructed = vocals + accompaniment

    residual = original - reconstructed

    original_rms = rms(original)

    relative_error = (
        rms(residual)
        / max(original_rms, 1e-12)
    )

    duration = len(original) / original_sr

    real_time_factor = (
        result["timings"]["total_seconds"]
        / duration
    )

    print("\n----- Signal Validation -----")

    print("Sample rate:", original_sr)
    print("Duration:", duration)

    print("Original shape:", original.shape)
    print("Vocal shape:", vocals.shape)

    print(
        "Accompaniment shape:",
        accompaniment.shape
    )

    print("Original RMS:", original_rms)
    print("Vocal RMS:", rms(vocals))

    print(
        "Accompaniment RMS:",
        rms(accompaniment)
    )

    print(
        "Reconstruction residual RMS:",
        rms(residual)
    )

    print(
        "Relative reconstruction error:",
        relative_error
    )

    print(
        "Vocal peak:",
        np.max(np.abs(vocals))
    )

    print(
        "Accompaniment peak:",
        np.max(np.abs(accompaniment))
    )

    print(
        "Real-time factor:",
        round(real_time_factor, 4)
    )

    print("\nStructural validation: PASSED")

    print(
        "Note: Reconstruction consistency "
        "does not establish separation quality."
    )


if __name__ == "__main__":
    main()
