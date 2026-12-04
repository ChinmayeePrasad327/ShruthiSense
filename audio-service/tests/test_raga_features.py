
import numpy as np

from app.ml.raga_features import (
    extract_pitch_histogram
)


# Mohanam reference pitches
semitones = np.array([
    0, 2, 4, 7, 9, 12
])

tonic_a = 196.0
tonic_b = 261.63

frequencies_a = (
    tonic_a * 2 ** (semitones / 12)
)

frequencies_b = (
    tonic_b * 2 ** (semitones / 12)
)

histogram_a = extract_pitch_histogram(
    frequencies_a,
    tonic_a
)

histogram_b = extract_pitch_histogram(
    frequencies_b,
    tonic_b
)

print("\n----- Tonic Invariance Test -----")

print("Feature count:", len(histogram_a))

print("Histogram A sum:", histogram_a.sum())

print("Histogram B sum:", histogram_b.sum())

print(
    "Histogram difference:",
    np.abs(histogram_a - histogram_b).sum()
)

invariant = np.allclose(
    histogram_a,
    histogram_b
)

print("Tonic invariant:", invariant)

assert invariant

assert np.isclose(histogram_a.sum(), 1.0)

assert len(histogram_a) == 120

print("\nAll feature tests PASSED")
