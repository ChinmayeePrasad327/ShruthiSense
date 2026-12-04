
import numpy as np

from collections import Counter

from app.ml.melodic_features import (
    extract_transition_features,
    PITCH_CLASSES
)


def extract_phrase_features(
    frequencies: np.ndarray,
    timestamps: np.ndarray,
    tonic: float,
    n: int = 3,
    min_duration: float = 0.05
):

    if n not in (2, 3, 4):
        raise ValueError("Supported n-gram orders: 2, 3, 4")

    # Reuse existing segmentation

    result = extract_transition_features(
        frequencies,
        timestamps,
        tonic,
        min_duration=min_duration
    )

    segments = result["segments"]

    hop = result["hop_duration"]

    sequences = []
    current_sequence = []

    previous_end = None

    # Reconstruct contiguous melodic sequences

    for segment in segments:

        start = segment["start_time"]

        end = start + segment["duration"]

        pitch_class = segment["pitch_class"]

        if previous_end is not None:

            gap = start - previous_end

            # Break across missing or rejected frames

            if abs(gap) > 0.5 * hop:

                if current_sequence:
                    sequences.append(current_sequence)

                current_sequence = []

        current_sequence.append(pitch_class)

        previous_end = end

    if current_sequence:
        sequences.append(current_sequence)

    # Extract n-grams

    counts = Counter()

    for sequence in sequences:

        for i in range(len(sequence) - n + 1):

            phrase = tuple(sequence[i:i + n])

            # Match transition extractor behavior:
            # exclude repeated adjacent pitch classes

            if any(
                a == b
                for a, b in zip(phrase, phrase[1:])
            ):
                continue

            counts[phrase] += 1

    # Fixed-length feature representation

    dimensions = 12 ** n

    vector = np.zeros(
        dimensions,
        dtype=np.float64
    )

    for phrase, count in counts.items():

        index = 0

        for pitch_class in phrase:

            index = index * 12 + pitch_class

        vector[index] = count

    total_phrases = int(vector.sum())

    if total_phrases > 0:
        vector /= total_phrases

    # Human-readable phrases

    top_phrases = []

    for phrase, count in counts.most_common(20):

        top_phrases.append({
            "phrase": " ".join(
                PITCH_CLASSES[p]
                for p in phrase
            ),
            "pitch_classes": phrase,
            "count": count,
            "relative_frequency": (
                count / total_phrases
            )
        })

    return {
        "n": n,
        "feature_vector": vector,
        "total_phrases": total_phrases,
        "unique_phrases": len(counts),
        "sequence_count": len(sequences),
        "longest_sequence": max(
            map(len, sequences),
            default=0
        ),
        "top_phrases": top_phrases,
        "counts": counts
    }
