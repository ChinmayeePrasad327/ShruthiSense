
import matplotlib.pyplot as plt

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch
from app.core.tonic_detector import estimate_tonic
from app.core.pitch_contour import analyze_pitch_contour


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

tonic_result = estimate_tonic(
    pitch["frequencies"],
    pitch["voiced_probability"]
)

tonic = tonic_result["tonic_frequency"]

contour = analyze_pitch_contour(
    pitch["frequencies"],
    pitch["timestamps"],
    tonic
)

print("\n----- Pitch Contour Analysis -----")

print("Tonic:", tonic)
print("Valid frames:", contour["valid_frames"])
print("Contour analysis completed")

time = contour["timestamps"]

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True
)

# Original and smoothed pitch
axes[0].plot(
    time,
    contour["raw_cents"],
    alpha=0.4,
    label="Raw pitch"
)

axes[0].plot(
    time,
    contour["smoothed_cents"],
    label="Smoothed pitch"
)

axes[0].axhline(
    0,
    linestyle="--",
    label="Reference Sa"
)

axes[0].set_title("Relative Pitch Contour")
axes[0].set_ylabel("Cents")
axes[0].legend()

# Pitch velocity
axes[1].plot(
    time,
    contour["velocity"]
)

axes[1].set_title("Pitch Velocity")
axes[1].set_ylabel("Cents/sec")

# Pitch acceleration
axes[2].plot(
    time,
    contour["acceleration"]
)

axes[2].set_title("Pitch Acceleration")
axes[2].set_ylabel("Cents/sec²")
axes[2].set_xlabel("Time (seconds)")

for ax in axes:
    ax.grid(True)

plt.tight_layout()
plt.show()
