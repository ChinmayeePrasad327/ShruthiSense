import numpy as np
from collections import Counter

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch
from app.core.tonic_detector import (
    estimate_tonic,
    note_to_frequency
)
from app.core.swara_mapper import map_pitch_contour


# Load sustained Sa recording
audio = load_audio("samples/test.mp4")

processed = preprocess_audio(
    audio["waveform"],
    audio["sample_rate"]
)

pitch = detect_pitch(
    processed["waveform"],
    processed["sample_rate"],
    start_time=processed["start_time"]
)

# Estimate reference Sa
tonic_result = estimate_tonic(
    pitch["frequencies"],
    pitch["voiced_probability"]
)

#tonic = tonic_result["tonic_frequency"]
tonic = note_to_frequency("G", octave=3)

print("\n----- Tonic Analysis -----")

for key, value in tonic_result.items():
    print(key, ":", value)


# Map detected frequencies to swaras
swara_results = map_pitch_contour(
    pitch["frequencies"],
    pitch["timestamps"],
    tonic
)

# Count swara frames
counts = Counter(
    result["swara"]
    for result in swara_results
    if result is not None
)

print("\n----- Swara Distribution -----")

for swara, count in counts.most_common():
    print(swara, ":", count)


print("\n----- First 10 Valid Frames -----")

valid_results = [
    result for result in swara_results
    if result is not None
]

for result in valid_results[:10]:

    print(
        f"Time: {result['timestamp']:.3f}s | "
        f"Pitch: {result['frequency']:.2f} Hz | "
        f"Swara: {result['swara']} | "
        f"Deviation: {result['deviation_cents']:.2f} cents"
    )

reference_tonic = note_to_frequency("G", octave=3)

estimated_tonic = tonic_result["tonic_frequency"]

error_cents = 1200 * np.log2(
    estimated_tonic / reference_tonic
)

print("\n----- Reference Comparison -----")
print("Selected shruti: G3")
print("Reference tonic:", reference_tonic)
print("Estimated tonic:", estimated_tonic)
print("Deviation in cents:", error_cents)