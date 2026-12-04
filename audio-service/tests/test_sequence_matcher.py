
import numpy as np

from app.music.sequence_matcher import (
    align_sequences,
    events_to_sequence,
    evaluate_scale_sequence
)

from app.music.raga_knowledge import get_raga


expected = [0, 2, 4, 7, 9, 12]


# Test 1: Perfect sequence

result = align_sequences(expected, expected)

assert result["edit_distance"] == 0
assert result["similarity"] == 1.0

print("Perfect sequence: PASSED")


# Test 2: Missing Ga

result = align_sequences(
    expected,
    [0, 2, 7, 9, 12]
)

assert result["edit_distance"] == 1

assert (
    result["operation_counts"]["deletion"]
    == 1
)

assert np.isclose(
    result["similarity"],
    5 / 6
)

print("Missing swara: PASSED")


# Test 3: Substitution

result = align_sequences(
    expected,
    [0, 2, 5, 7, 9, 12]
)

assert result["edit_distance"] == 1

assert (
    result["operation_counts"]["substitution"]
    == 1
)

print("Substituted swara: PASSED")


# Test 4: Additional swara

result = align_sequences(
    expected,
    [0, 2, 4, 5, 7, 9, 12]
)

assert result["edit_distance"] == 1

assert (
    result["operation_counts"]["insertion"]
    == 1
)

print("Additional swara: PASSED")


# Test 5: Reversed melodic direction

result = align_sequences(
    expected,
    expected[::-1]
)

assert result["similarity"] < 1.0

print("Melodic direction: PASSED")


# Test 6: Duplicate candidate compression

events = [
    {"semitone": note}
    for note in [0, 0, 2, 2, 4, 7, 7, 12]
]

assert events_to_sequence(events) == [
    0, 2, 4, 7, 12
]

print("Duplicate compression: PASSED")


# Test 7: Complete arohana and avarohana

raga = get_raga("Mōhanaṁ")

notes = raga.arohana + raga.avarohana[1:]

events = [
    {"semitone": note}
    for note in notes
]

result = evaluate_scale_sequence(
    events,
    raga
)

assert result["similarity"] == 1.0

print("Complete scale alignment: PASSED")


# Test 8: Empty evidence

result = evaluate_scale_sequence([], raga)

assert (
    result["status"]
    == "insufficient_evidence"
)

print("Empty evidence: PASSED")

print("\nAll sequence matcher tests PASSED")
