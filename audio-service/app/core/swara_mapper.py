
import numpy as np


SWARA_MAP = {
    0: "S",
    1: "R1",
    2: "R2/G1",
    3: "R3/G2",
    4: "G3",
    5: "M1",
    6: "M2",
    7: "P",
    8: "D1",
    9: "D2/N1",
    10: "D3/N2",
    11: "N3"
}


def map_frequency_to_swara(
    frequency: float,
    tonic: float
):

    if not np.isfinite(tonic) or tonic <= 0:
        raise ValueError("Invalid tonic frequency")

    if not np.isfinite(frequency) or frequency <= 0:
        return None

    # Convert frequency ratio to cents
    cents = 1200 * np.log2(
        frequency / tonic
    )

    # Find nearest semitone
    semitone = int(np.round(cents / 100))

    # Identify octave and swara position
    octave = semitone // 12
    position = semitone % 12

    swara = SWARA_MAP[position]

    # Calculate deviation from expected pitch
    expected_cents = semitone * 100

    deviation = cents - expected_cents

    expected_frequency = tonic * (
        2 ** (semitone / 12)
    )

    return {
        "frequency": float(frequency),
        "swara": swara,
        "octave": octave,
        "relative_cents": float(cents),
        "deviation_cents": float(deviation),
        "expected_frequency": float(
            expected_frequency
        )
    }


def map_pitch_contour(
    frequencies: np.ndarray,
    timestamps: np.ndarray,
    tonic: float
):

    if len(frequencies) != len(timestamps):
        raise ValueError("Pitch and timestamp mismatch")

    results = []

    for frequency, timestamp in zip(
        frequencies,
        timestamps
    ):

        mapped = map_frequency_to_swara(
            frequency,
            tonic
        )

        if mapped is not None:
            mapped["timestamp"] = float(timestamp)

        results.append(mapped)

    return results
