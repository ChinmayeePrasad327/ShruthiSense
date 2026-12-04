
import numpy as np

from app.core.audio_transform import validate_audio


MIN_GAIN = 0.0
MAX_GAIN = 1.5


def validate_gain(gain):

    gain = float(gain)

    if not np.isfinite(gain):
        raise ValueError("Gain must be finite.")

    if not MIN_GAIN <= gain <= MAX_GAIN:
        raise ValueError(
            "Gain must be between 0 and 1.5."
        )

    return gain


def calculate_rms(signal):

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    return float(
        np.sqrt(np.mean(signal ** 2))
    )


def mix_stems(
    vocals,
    accompaniment,
    sample_rate,
    vocal_gain=1.0,
    accompaniment_gain=1.0,
    mute_vocals=False,
    mute_accompaniment=False,
    prevent_clipping=True
):

    vocals = validate_audio(
        vocals,
        sample_rate
    )

    accompaniment = validate_audio(
        accompaniment,
        sample_rate
    )

    if vocals.shape != accompaniment.shape:
        raise ValueError(
            "Stem shapes must match."
        )

    vocal_gain = validate_gain(
        vocal_gain
    )

    accompaniment_gain = validate_gain(
        accompaniment_gain
    )

    effective_vocal_gain = (
        0.0 if mute_vocals else vocal_gain
    )

    effective_accompaniment_gain = (
        0.0
        if mute_accompaniment
        else accompaniment_gain
    )

    # Use float64 for intermediate mixing.

    weighted_vocals = (
        vocals.astype(np.float64)
        * effective_vocal_gain
    )

    weighted_accompaniment = (
        accompaniment.astype(np.float64)
        * effective_accompaniment_gain
    )

    mixture = (
        weighted_vocals
        + weighted_accompaniment
    )

    peak_before = float(
        np.max(np.abs(mixture))
    )

    safety_gain = 1.0

    if prevent_clipping:

        safety_gain = min(
            1.0,
            0.99 / max(peak_before, 1e-12)
        )

        mixture *= safety_gain

    mixture = mixture.astype(
        np.float32
    )

    if not np.isfinite(mixture).all():
        raise ValueError(
            "Invalid mixture values."
        )

    return {
        "waveform": mixture,

        "sample_rate": sample_rate,

        "duration": len(mixture) / sample_rate,

        "channels": (
            1 if mixture.ndim == 1
            else mixture.shape[1]
        ),

        "vocal_gain": vocal_gain,

        "accompaniment_gain":
            accompaniment_gain,

        "effective_vocal_gain":
            effective_vocal_gain,

        "effective_accompaniment_gain":
            effective_accompaniment_gain,

        "mute_vocals": mute_vocals,

        "mute_accompaniment":
            mute_accompaniment,

        "peak_before_safety":
            peak_before,

        "peak_after_safety": float(
            np.max(np.abs(mixture))
        ),

        "safety_gain": float(safety_gain),

        "clipping_prevented": (
            prevent_clipping
            and safety_gain < 1.0
        ),

        "output_rms": calculate_rms(
            mixture
        )
    }
