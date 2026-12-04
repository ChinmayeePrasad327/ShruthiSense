
import numpy as np
import matplotlib.pyplot as plt

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch


# 1. Load recording
audio = load_audio("samples/test.mp4")

# 2. Preprocess recording
processed = preprocess_audio(
    audio["waveform"],
    audio["sample_rate"]
)

# 3. Detect pitch
pitch = detect_pitch(
    processed["waveform"],
    processed["sample_rate"],
    start_time=processed["start_time"]
)

# 4. Display statistics
print("\n----- ShrutiSense Pitch Analysis -----")

print("Total frames:", pitch["total_frames"])
print("Voiced frames:", pitch["voiced_frames"])

print(
    "Voiced percentage:",
    round(pitch["voiced_percentage"], 2),
    "%"
)

for key, value in pitch["statistics"].items():

    if value is not None:
        print(key, ":", round(value, 2), "Hz")
    else:
        print(key, ": Not detected")


# 5. Generate waveform timestamps
waveform = processed["waveform"]
sr = processed["sample_rate"]

time = (
    np.arange(len(waveform)) / sr
    + processed["start_time"]
)

# 6. Visualize results
fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True
)

# Waveform
axes[0].plot(time, waveform)
axes[0].set_title("Preprocessed Audio Waveform")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

# Pitch contour
axes[1].plot(
    pitch["timestamps"],
    pitch["frequencies"],
    marker=".",
    markersize=2
)

axes[1].set_title("Fundamental Frequency - pYIN")
axes[1].set_ylabel("Frequency (Hz)")
axes[1].grid(True)

median = pitch["statistics"]["median_pitch"]

if median is not None:

    axes[1].axhline(
        median,
        linestyle="--",
        label=f"Median: {median:.2f} Hz"
    )

    axes[1].legend()

# Voicing probability
axes[2].plot(
    pitch["timestamps"],
    pitch["voiced_probability"]
)

axes[2].set_title("Voicing Probability")
axes[2].set_ylabel("Probability")
axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylim(0, 1.05)
axes[2].grid(True)

plt.tight_layout()
plt.show()
