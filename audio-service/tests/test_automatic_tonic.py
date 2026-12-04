
import numpy as np

from app.core.automatic_tonic import (
    estimate_tonic_candidates,
    circular_distance,
    REFERENCE_FREQUENCY
)


def cents_error(detected, expected):

    return abs(
        1200 * np.log2(
            detected / expected
        )
    )


def best_candidate_error(result, expected):

    return min(
        cents_error(frequency, expected)

        for frequency in
        result["candidates"][0]["frequency_options"]
    )


def generate_pitch(
    tonic,
    semitones,
    frame_counts
):

    return np.concatenate([

        np.full(
            count,
            tonic * 2 ** (note / 12)
        )

        for note, count in zip(
            semitones,
            frame_counts
        )
    ])


# Test 1: Sustained tonic.

pitch = np.full(500, 194.0)

result = estimate_tonic_candidates(pitch)

assert result["status"] == "success"

assert best_candidate_error(
    result, 194
) < 10

print("Sustained tonic: PASSED")


# Test 2: Mohanam with prominent Sa and Pa.

pitch = generate_pitch(
    196,
    [0, 2, 4, 7, 9, 12],
    [300, 80, 80, 200, 80, 150]
)

result = estimate_tonic_candidates(pitch)

assert best_candidate_error(
    result, 196
) < 10

print("Mohanam pitch distribution: PASSED")


# Test 3: Different tonic.

pitch = generate_pitch(
    261.63,
    [0, 2, 4, 7, 9, 12],
    [300, 80, 80, 200, 80, 150]
)

result = estimate_tonic_candidates(pitch)

assert best_candidate_error(
    result, 261.63
) < 10

print("Transposed melody: PASSED")


# Test 4: Silence and invalid pitch.

pitch = np.concatenate([
    np.full(300, 194.0),
    np.zeros(100),
    np.full(100, np.nan)
])

result = estimate_tonic_candidates(pitch)

assert result["valid_frames"] == 300

assert best_candidate_error(
    result, 194
) < 10

print("Silence handling: PASSED")


# Test 5: Insufficient evidence.

result = estimate_tonic_candidates(
    np.zeros(100)
)

assert (
    result["status"]
    == "insufficient_evidence"
)

print("Insufficient evidence: PASSED")


# Test 6: Confidence filtering.

pitch = np.concatenate([
    np.full(300, 194.0),
    np.full(500, 250.0)
])

probability = np.concatenate([
    np.full(300, 0.95),
    np.full(500, 0.10)
])

result = estimate_tonic_candidates(
    pitch,
    voiced_probability=probability
)

assert result["valid_frames"] == 300

assert best_candidate_error(
    result, 194
) < 10

print("Confidence filtering: PASSED")


# Test 7: Octave ambiguity.

pitch = np.full(300, 388.0)

result = estimate_tonic_candidates(
    pitch,
    min_tonic=100,
    max_tonic=400
)

options = result["candidates"][0][
    "frequency_options"
]

assert any(
    cents_error(f, 194) < 10
    for f in options
)

assert any(
    cents_error(f, 388) < 10
    for f in options
)

print("Octave equivalence: PASSED")


# Test 8: Circular histogram boundary.

pitch = np.full(300, 220.0)

result = estimate_tonic_candidates(pitch)

assert best_candidate_error(
    result, 220
) < 10

print("Circular boundary handling: PASSED")


print("\nAll automatic tonic tests PASSED")
