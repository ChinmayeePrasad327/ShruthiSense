
import numpy as np

from app.ml.phrase_features import (
    extract_phrase_features
)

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


# Test 1: Known Mohanam sequence

f, t = generate_melody(
    [0, 2, 4, 7, 9, 12]
)

result = extract_phrase_features(
    f, t, TONIC
)

assert result["feature_vector"].shape == (1728,)

assert result["total_phrases"] == 4

assert result["counts"][(0, 2, 4)] == 1
assert result["counts"][(2, 4, 7)] == 1
assert result["counts"][(4, 7, 9)] == 1
assert result["counts"][(7, 9, 0)] == 1

assert np.isclose(
    result["feature_vector"].sum(),
    1.0
)

print("Known melodic phrase extraction: PASSED")


# Test 2: Same histogram and bigrams,
# but different trigrams

f1, t1 = generate_melody(
    [0, 2, 0, 4, 0]
)

f2, t2 = generate_melody(
    [0, 4, 0, 2, 0]
)

h1 = extract_pitch_histogram(f1, TONIC)
h2 = extract_pitch_histogram(f2, TONIC)

b1 = extract_transition_features(
    f1, t1, TONIC
)

b2 = extract_transition_features(
    f2, t2, TONIC
)

p1 = extract_phrase_features(
    f1, t1, TONIC
)

p2 = extract_phrase_features(
    f2, t2, TONIC
)

assert np.allclose(h1, h2)

assert np.allclose(
    b1["feature_vector"],
    b2["feature_vector"]
)

assert not np.allclose(
    p1["feature_vector"],
    p2["feature_vector"]
)

print("Higher-order sequence discrimination: PASSED")


# Test 3: Tonic invariance

new_tonic = 261.63

f3, t3 = generate_melody(
    [0, 2, 4, 7, 9, 12],
    tonic=new_tonic
)

p3 = extract_phrase_features(
    f3, t3, new_tonic
)

assert np.allclose(
    result["feature_vector"],
    p3["feature_vector"]
)

print("Tonic invariance: PASSED")


# Test 4: Silence breaks phrases

frequencies = np.concatenate([
    np.full(45, TONIC),
    np.full(45, TONIC * 2 ** (2 / 12)),
    np.zeros(45),
    np.full(45, TONIC * 2 ** (4 / 12))
])

timestamps = (
    np.arange(len(frequencies))
    / FRAME_RATE
)

p4 = extract_phrase_features(
    frequencies,
    timestamps,
    TONIC
)

assert p4["total_phrases"] == 0

print("Silence handling: PASSED")


# Test 5: Short rejected segments
# must not be bridged

frequencies = np.concatenate([
    np.full(45, TONIC),
    np.full(45, TONIC * 2 ** (2 / 12)),
    np.full(3, TONIC * 2 ** (3 / 12)),
    np.full(45, TONIC * 2 ** (4 / 12))
])

timestamps = (
    np.arange(len(frequencies))
    / FRAME_RATE
)

p5 = extract_phrase_features(
    frequencies,
    timestamps,
    TONIC
)

assert p5["total_phrases"] == 0

print("Short segment handling: PASSED")


# Test 6: Timestamp gaps

f6, t6 = generate_melody([0, 2, 4])

t6[90:] += 0.5

p6 = extract_phrase_features(
    f6, t6, TONIC
)

assert p6["total_phrases"] == 0

print("Timestamp gap handling: PASSED")


# Test 7: Bigram consistency

bigram = extract_phrase_features(
    f, t, TONIC, n=2
)

original = extract_transition_features(
    f, t, TONIC
)

assert np.allclose(
    bigram["feature_vector"],
    original["feature_vector"]
)

print("Bigram consistency: PASSED")


print("\nAll phrase feature tests PASSED")
