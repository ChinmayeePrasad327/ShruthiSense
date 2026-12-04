
import numpy as np


def estimate_tonic(
    frequencies: np.ndarray,
    voiced_probability: np.ndarray,
    min_probability: float = 0.5
):

    # Select reliable voiced frames
    valid_mask = (
        np.isfinite(frequencies)
        & (frequencies > 0)
        & (voiced_probability >= min_probability)
    )

    valid_frequencies = frequencies[valid_mask]

    if valid_frequencies.size == 0:
        raise ValueError(
            "No reliable pitch detected for tonic estimation"
        )

    # Initial tonic estimate
    tonic = float(np.median(valid_frequencies))

    # Convert pitch deviations into cents
    deviations = 1200 * np.log2(
        valid_frequencies / tonic
    )

    # Remove frames far from the initial tonic
    stable_mask = np.abs(deviations) <= 50

    stable_frequencies = valid_frequencies[stable_mask]

    if stable_frequencies.size == 0:
        raise ValueError("No stable tonic detected")

    # Refine tonic estimate
    tonic = float(np.median(stable_frequencies))

    deviations = 1200 * np.log2(
        stable_frequencies / tonic
    )

    return {
        "tonic_frequency": tonic,
        "pitch_deviation_cents": float(
            np.std(deviations)
        ),
        "stable_frames": int(
            stable_frequencies.size
        ),
        "stability_percentage": float(
            stable_frequencies.size
            / valid_frequencies.size * 100
        ),
        "method": "sustained_sa_calibration"
    }

def note_to_frequency(
    note: str,
    octave: int = 3,
    tuning: float = 440.0
):

    notes = {
        "C": 0,
        "C#": 1,
        "D": 2,
        "D#": 3,
        "E": 4,
        "F": 5,
        "F#": 6,
        "G": 7,
        "G#": 8,
        "A": 9,
        "A#": 10,
        "B": 11
    }

    note = note.strip().upper()

    if note not in notes:
        raise ValueError("Invalid musical note")

    if not np.isfinite(tuning) or tuning <= 0:
        raise ValueError("Invalid tuning frequency")

    midi_number = (
        12 * (octave + 1) + notes[note]
    )

    frequency = tuning * (
        2 ** ((midi_number - 69) / 12)
    )

    return float(frequency)
