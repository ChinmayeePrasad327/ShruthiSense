
import numpy as np

from app.ml.melodic_features import (
    extract_transition_features
)

from app.ml.raga_features import (
    extract_pitch_histogram
)


TONIC = 196.0
FRAME_RATE = 225
FRAMES_PER_NOTE = 45


def generate_melody(sequence, tonic=TONIC):

    sequence = np.asarray(sequence)

    frequencies = tonic * (
        2.0 ** (sequence / 12)
    )

    frequencies = np.repeat(
        frequencies,
        FRAMES_PER_NOTE
    )

    timestamps = (
        np.arange(len(frequencies))
        / FRAME_RATE
    )

    return frequencies, timestamps


# Test 1: Ascending Mohanam

ascending = [0, 2, 4, 7, 9, 12]

f1, t1 = generate_melody(ascending)

result1 = extract_transition_features(
    f1, t1, TONIC
)

assert result1["total_transitions"] == 5

assert result1["feature_vector"].shape == (144,)

assert np.isclose(
    result1["feature_vector"].sum(),
    1.0
)

assert result1["transition_matrix"][0, 2] == 1
assert result1["transition_matrix"][2, 4] == 1
assert result1["transition_matrix"][4, 7] == 1
assert result1["transition_matrix"][7, 9] == 1
assert result1["transition_matrix"][9, 0] == 1

print("Ascending Mohanam: PASSED")


# Test 2: Descending Mohanam

descending = [12, 9, 7, 4, 2, 0]

f2, t2 = generate_melody(descending)

result2 = extract_transition_features(
    f2, t2, TONIC
)

assert result2["total_transitions"] == 5

assert not np.allclose(
    result1["feature_vector"],
    result2["feature_vector"]
)

print("Descending Mohanam: PASSED")


# Test 3: Same histogram,
# different melodic sequence

hist1 = extract_pitch_histogram(
    f1, TONIC
)

hist2 = extract_pitch_histogram(
    f2, TONIC
)

assert np.allclose(hist1, hist2)

assert not np.allclose(
    result1["feature_vector"],
    result2["feature_vector"]
)

print("Temporal discrimination: PASSED")


# Test 4: Tonic invariance

new_tonic = 261.63

f3, t3 = generate_melody(
    ascending,
    tonic=new_tonic
)

result3 = extract_transition_features(
    f3, t3, new_tonic
)

assert np.allclose(
    result1["feature_vector"],
    result3["feature_vector"]
)

print("Tonic invariance: PASSED")


# Test 5: Silence handling

frequencies = np.concatenate([
    np.full(45, TONIC),
    np.zeros(45),
    np.full(45, TONIC * 2 ** (7 / 12))
])

timestamps = (
    np.arange(len(frequencies))
    / FRAME_RATE
)

result4 = extract_transition_features(
    frequencies,
    timestamps,
    TONIC
)

assert result4["total_transitions"] == 0

print("Silence handling: PASSED")


# Test 6: Short segment rejection

frequencies = np.concatenate([
    np.full(45, TONIC),
    np.full(3, TONIC * 2 ** (2 / 12)),
    np.full(45, TONIC * 2 ** (4 / 12))
])

timestamps = (
    np.arange(len(frequencies))
    / FRAME_RATE
)

result5 = extract_transition_features(
    frequencies,
    timestamps,
    TONIC
)

assert result5["rejected_segments"] == 1
assert result5["total_transitions"] == 0

print("Short segment rejection: PASSED")


# Test 7: Missing timestamp region

frequencies, timestamps = generate_melody(
    [0, 7]
)

timestamps[FRAMES_PER_NOTE:] += 0.5

result6 = extract_transition_features(
    frequencies,
    timestamps,
    TONIC
)

assert result6["total_transitions"] == 0

print("Timestamp gap handling: PASSED")


print("\nAll melodic feature tests PASSED")
