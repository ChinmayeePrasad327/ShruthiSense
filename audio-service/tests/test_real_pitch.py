
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.raga_features import (
    normalize_pitch,
    extract_pitch_histogram
)


metadata_path = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "carnatic_metadata.csv"
)

df = pd.read_csv(metadata_path)

record = df.iloc[0]

pitch = load_pitch_file(
    record["pitch_path"]
)

tonic = load_tonic_file(
    record["tonic_fine_path"]
)

timestamps = pitch["timestamps"]
frequencies = pitch["frequencies"]

cents = normalize_pitch(
    frequencies,
    tonic
)

histogram = extract_pitch_histogram(
    frequencies,
    tonic,
    bins=120
)


print("\n----- Recording Information -----")

print("Recording:", record["recording"])
print("Artist:", record["artist"])
print("Raga:", record["raga_name"])

print("\n----- Pitch Statistics -----")

print("Tonic:", round(tonic, 2), "Hz")

print(
    "Duration:",
    round(pitch["duration"] / 60, 2),
    "minutes"
)

print("Total frames:", pitch["total_frames"])
print("Voiced frames:", pitch["voiced_frames"])

print(
    "Voiced percentage:",
    round(pitch["voiced_percentage"], 2)
)

print(
    "Pitch frames per second:",
    round(pitch["frame_rate"], 2)
)

print("\n----- ML Feature Vector -----")

print("Feature shape:", histogram.shape)

print("Histogram sum:", histogram.sum())

print(
    "First 20 features:",
    np.round(histogram[:20], 5)
)


# Select 15 seconds from the first voiced frame

voiced_indices = np.flatnonzero(
    pitch["voiced_mask"]
)

start_time = timestamps[voiced_indices[0]]

display_mask = (
    (timestamps >= start_time)
    & (timestamps <= start_time + 15)
)


fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 12)
)

# Plot 1: Absolute pitch

axes[0].plot(
    timestamps[display_mask],
    frequencies[display_mask],
    linewidth=1
)

axes[0].axhline(
    tonic,
    linestyle="--",
    label="Reference Sa"
)

axes[0].set_title(
    "Absolute Pitch Contour"
)

axes[0].set_ylabel("Frequency (Hz)")
axes[0].set_xlabel("Time (seconds)")
axes[0].legend()
axes[0].grid(alpha=0.3)


# Plot 2: Tonic-normalized pitch

axes[1].plot(
    timestamps[display_mask],
    cents[display_mask],
    linewidth=1
)

axes[1].axhline(
    0,
    linestyle="--",
    label="Sa"
)

axes[1].set_title(
    "Tonic-Normalized Pitch Contour"
)

axes[1].set_ylabel("Relative cents")
axes[1].set_xlabel("Time (seconds)")
axes[1].legend()
axes[1].grid(alpha=0.3)


# Plot 3: Complete recording pitch histogram

bin_positions = np.arange(120) * 10

axes[2].bar(
    bin_positions,
    histogram,
    width=9
)

axes[2].set_xticks(
    np.arange(0, 1200, 100)
)

axes[2].set_xticklabels([
    "S", "R1", "R2/G1", "R3/G2",
    "G3", "M1", "M2", "P",
    "D1", "D2/N1", "D3/N2", "N3"
])

axes[2].set_title(
    "Tonic-Normalized Pitch Histogram"
)

axes[2].set_ylabel("Relative pitch occurrence")
axes[2].set_xlabel("Swara reference positions")
axes[2].grid(alpha=0.3)


fig.suptitle(
    f"{record['recording']} - {record['raga_name']}"
)

plt.tight_layout()

output_path = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "sample_pitch_analysis.png"
)

plt.savefig(output_path, dpi=200)

print("\nVisualization saved:", output_path)

plt.show()
