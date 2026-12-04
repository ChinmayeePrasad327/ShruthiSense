
import matplotlib.pyplot as plt

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch
from app.core.tonic_detector import estimate_tonic
from app.core.pitch_contour import analyze_pitch_contour
from app.core.gamaka_features import extract_gamaka_features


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

tonic = estimate_tonic(
    pitch["frequencies"],
    pitch["voiced_probability"]
)["tonic_frequency"]

contour = analyze_pitch_contour(
    pitch["frequencies"],
    pitch["timestamps"],
    tonic
)

features = extract_gamaka_features(contour)

print("\n----- Gamaka Feature Analysis -----")

print("Reference tonic:", tonic)
print("Voiced regions:", len(features))

for index, region in enumerate(features):

    print(f"\n----- Region {index + 1} -----")

    for key, value in region.items():

        if key.endswith("_timestamps"):
            continue

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


# Visualize pitch and detected extrema
plt.figure(figsize=(13, 6))

plt.plot(
    contour["timestamps"],
    contour["raw_cents"],
    alpha=0.3,
    label="Raw pitch"
)

plt.plot(
    contour["timestamps"],
    contour["smoothed_cents"],
    label="Smoothed pitch"
)

for region in features:

    for timestamp in region["peak_timestamps"]:

        plt.axvline(
            timestamp,
            color="green",
            alpha=0.5,
            linestyle="--"
        )

    for timestamp in region["trough_timestamps"]:

        plt.axvline(
            timestamp,
            color="red",
            alpha=0.5,
            linestyle="--"
        )

plt.axhline(
    0,
    linestyle=":",
    label="Reference Sa"
)

plt.title("ShrutiSense - Melodic Movement Analysis")
plt.xlabel("Time (seconds)")
plt.ylabel("Relative Pitch (cents)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
