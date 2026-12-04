
import numpy as np


PITCH_CLASSES = [
    "S",
    "R1",
    "R2/G1",
    "R3/G2",
    "G3",
    "M1",
    "M2",
    "P",
    "D1",
    "D2/N1",
    "D3/N2",
    "N3"
]


def extract_transition_features(
    frequencies: np.ndarray,
    timestamps: np.ndarray,
    tonic: float,
    min_duration: float = 0.05,
    gap_factor: float = 1.5
):

    frequencies = np.asarray(
        frequencies, dtype=float
    )

    timestamps = np.asarray(
        timestamps, dtype=float
    )

    # Input validation

    if frequencies.ndim != 1 or timestamps.ndim != 1:
        raise ValueError("Expected 1D arrays")

    if len(frequencies) != len(timestamps):
        raise ValueError("Pitch and timestamp mismatch")

    if len(timestamps) < 2:
        raise ValueError("Insufficient pitch frames")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid timestamps")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must increase")

    if not np.isfinite(tonic) or tonic <= 0:
        raise ValueError("Invalid tonic")

    if min_duration <= 0 or gap_factor <= 1:
        raise ValueError("Invalid segmentation settings")

    hop_duration = float(
        np.median(np.diff(timestamps))
    )

    # Identify valid pitch frames

    valid = (
        np.isfinite(frequencies)
        & (frequencies > 0)
    )

    if not np.any(valid):
        raise ValueError("No valid pitch frames")

    # -1 represents unvoiced frames

    pitch_classes = np.full(
        len(frequencies),
        -1,
        dtype=np.int16
    )

    relative_cents = 1200 * np.log2(
        frequencies[valid] / tonic
    )

    semitones = np.rint(
        relative_cents / 100
    ).astype(int)

    pitch_classes[valid] = semitones % 12

    # Find segment boundaries:
    # pitch changes or timestamp gaps

    pitch_changes = (
        np.diff(pitch_classes) != 0
    )

    time_gaps = (
        np.diff(timestamps)
        > gap_factor * hop_duration
    )

    boundaries = np.flatnonzero(
        pitch_changes | time_gaps
    ) + 1

    starts = np.concatenate((
        [0],
        boundaries
    ))

    ends = np.concatenate((
        boundaries,
        [len(pitch_classes)]
    ))

    transition_matrix = np.zeros(
        (12, 12),
        dtype=np.int64
    )

    segments = []

    previous_class = None
    previous_end = None

    rejected_segments = 0

    for start, end in zip(starts, ends):

        current_class = int(
            pitch_classes[start]
        )

        duration = (
            timestamps[end - 1]
            - timestamps[start]
            + hop_duration
        )

        # Silence breaks continuity

        if current_class == -1:

            previous_class = None
            previous_end = None

            continue

        # Reject short pitch events

        if duration + 1e-9 < min_duration:

            rejected_segments += 1

            previous_class = None
            previous_end = None

            continue

        # Count only contiguous transitions

        if previous_class is not None:

            gap = (
                timestamps[start]
                - timestamps[previous_end - 1]
            )

            contiguous = (
                previous_end == start
                and gap <= gap_factor * hop_duration
            )

            if (
                contiguous
                and previous_class != current_class
            ):

                transition_matrix[
                    previous_class,
                    current_class
                ] += 1

        segments.append({
            "pitch_class": current_class,
            "swara": PITCH_CLASSES[current_class],
            "start_time": float(timestamps[start]),
            "duration": float(duration),
            "frames": int(end - start)
        })

        previous_class = current_class
        previous_end = end

    total_transitions = int(
        transition_matrix.sum()
    )

    normalized_matrix = (
        transition_matrix.astype(float)
    )

    if total_transitions > 0:

        normalized_matrix /= total_transitions

    feature_vector = (
        normalized_matrix.flatten()
    )

    return {
        "transition_matrix": transition_matrix,
        "normalized_matrix": normalized_matrix,
        "feature_vector": feature_vector,
        "total_transitions": total_transitions,
        "accepted_segments": len(segments),
        "rejected_segments": rejected_segments,
        "segments": segments,
        "hop_duration": hop_duration
    }
