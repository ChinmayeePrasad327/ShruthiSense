
import numpy as np
import librosa


MIN_SEMITONES = -12.0
MAX_SEMITONES = 12.0

MIN_TEMPO = 0.5
MAX_TEMPO = 2.0


def validate_audio(waveform, sample_rate):

    audio = np.asarray(
        waveform,
        dtype=np.float32
    )

    if audio.ndim not in (1, 2):
        raise ValueError(
            "Expected mono or stereo audio."
        )

    if audio.size == 0:
        raise ValueError("Empty audio.")

    if audio.ndim == 2:
        if audio.shape[1] not in (1, 2):
            raise ValueError(
                "Expected shape (samples, channels)."
            )

    if not np.isfinite(audio).all():
        raise ValueError(
            "Audio contains non-finite values."
        )

    if (
        not isinstance(sample_rate, (int, np.integer))
        or sample_rate <= 0
    ):
        raise ValueError("Invalid sample rate.")

    return audio


def to_librosa_format(audio):

    # SoundFile uses (samples, channels).
    # Librosa uses (..., samples).

    if audio.ndim == 2:
        return audio.T

    return audio


def from_librosa_format(audio):

    if audio.ndim == 2:
        return audio.T

    return audio


def shift_pitch(
    waveform,
    sample_rate,
    semitones=0.0
):

    audio = validate_audio(
        waveform,
        sample_rate
    )

    semitones = float(semitones)

    if not np.isfinite(semitones):
        raise ValueError("Invalid pitch shift.")

    if not MIN_SEMITONES <= semitones <= MAX_SEMITONES:
        raise ValueError(
            "Pitch shift must be between "
            "-12 and +12 semitones."
        )

    # Avoid unnecessary DSP for identity operations.

    if semitones == 0:
        return audio.copy()

    transformed = librosa.effects.pitch_shift(
        to_librosa_format(audio),
        sr=sample_rate,
        n_steps=semitones,
        bins_per_octave=12
    )

    transformed = from_librosa_format(
        transformed
    )

    return validate_audio(
        transformed,
        sample_rate
    )


def stretch_time(
    waveform,
    sample_rate,
    rate=1.0
):

    audio = validate_audio(
        waveform,
        sample_rate
    )

    rate = float(rate)

    if not np.isfinite(rate):
        raise ValueError("Invalid tempo rate.")

    if not MIN_TEMPO <= rate <= MAX_TEMPO:
        raise ValueError(
            "Tempo must be between 0.5 and 2.0."
        )

    if rate == 1.0:
        return audio.copy()

    transformed = librosa.effects.time_stretch(
        to_librosa_format(audio),
        rate=rate
    )

    transformed = from_librosa_format(
        transformed
    )

    return validate_audio(
        transformed,
        sample_rate
    )


def transform_audio(
    waveform,
    sample_rate,
    semitones=0.0,
    tempo=1.0
):

    audio = validate_audio(
        waveform,
        sample_rate
    )

    original_samples = len(audio)

    # Stage 1: Independent pitch modification.

    transformed = shift_pitch(
        audio,
        sample_rate,
        semitones
    )

    # Stage 2: Independent tempo modification.

    transformed = stretch_time(
        transformed,
        sample_rate,
        tempo
    )

    peak = float(
        np.max(np.abs(transformed))
    )

    # Attenuate only when clipping is possible.
    # Do not normalize every output unnecessarily.

    gain = min(
        1.0,
        0.99 / max(peak, 1e-12)
    )

    transformed = (
        transformed * gain
    ).astype(np.float32)

    return {
        "waveform": transformed,

        "sample_rate": sample_rate,

        "original_samples": original_samples,

        "transformed_samples": len(transformed),

        "original_duration":
            original_samples / sample_rate,

        "transformed_duration":
            len(transformed) / sample_rate,

        "pitch_shift_semitones":
            float(semitones),

        "pitch_frequency_ratio":
            float(2 ** (semitones / 12)),

        "tempo_rate": float(tempo),

        "applied_gain": float(gain),

        "output_peak": float(
            np.max(np.abs(transformed))
        ),

        "channels": (
            1 if transformed.ndim == 1
            else transformed.shape[1]
        )
    }
