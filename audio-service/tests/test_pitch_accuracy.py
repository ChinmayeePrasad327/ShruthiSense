
import numpy as np

from app.core.pitch_detector import detect_pitch


sr = 22050
duration = 3

test_frequencies = [
    130.81,   # C3
    185.00,   # F#3
    196.00,   # G3
    220.00,   # A3
    261.63,   # C4
    392.00,   # G4
    440.00    # A4
]

time = np.arange(int(sr * duration)) / sr

print("\n----- Pitch Accuracy Test -----")

for expected in test_frequencies:

    # Generate a known sine wave
    waveform = (
        0.5 * np.sin(
            2 * np.pi * expected * time
        )
    ).astype(np.float32)

    result = detect_pitch(waveform, sr)

    detected = result["statistics"]["median_pitch"]

    if detected is None:
        print("Pitch not detected:", expected)
        continue

    error_hz = abs(detected - expected)

    error_cents = 1200 * np.log2(
        detected / expected
    )

    print(f"\nExpected: {expected:.2f} Hz")
    print(f"Detected: {detected:.2f} Hz")
    print(f"Absolute error: {error_hz:.4f} Hz")
    print(f"Pitch error: {error_cents:.2f} cents")

    if abs(error_cents) <= 10:
        print("Result: PASS")
    else:
        print("Result: FAIL")
