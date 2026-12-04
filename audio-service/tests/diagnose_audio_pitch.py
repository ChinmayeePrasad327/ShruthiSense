import argparse
import numpy as np
import matplotlib.pyplot as plt

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch
from app.ml.raga_features import extract_pitch_histogram
from app.ml.dataset_loader import PROJECT_ROOT


parser = argparse.ArgumentParser()

parser.add_argument("audio_path")
parser.add_argument("--tonic", type=float, required=True)

args = parser.parse_args()

tonic = args.tonic

if not np.isfinite(tonic) or tonic <= 0:
    raise ValueError("Invalid tonic")

audio = load_audio(args.audio_path)

processed = preprocess_audio(
    audio["waveform"],
    audio["sample_rate"]
)

pitch = detect_pitch(
    processed["waveform"],
    processed["sample_rate"],
    start_time=processed["start_time"]
)

frequencies = np.asarray(
    pitch["frequencies"], dtype=float
).copy()

timestamps = np.asarray(pitch["timestamps"])

voiced = np.asarray(
    pitch["voiced_flag"], dtype=bool
)

valid = (
    voiced
    & np.isfinite(frequencies)
    & (frequencies > 0)
)

frequencies[~valid] = np.nan

if not valid.any():
    raise ValueError("No valid pitch frames")

# Convert pitch into tonic-relative cents

cents = np.full(len(frequencies), np.nan)

cents[valid] = (
    1200 * np.log2(frequencies[valid] / tonic)
)

semitones = np.rint(
    cents[valid] / 100
).astype(int)

pitch_classes = semitones % 12

SWARAS = [
    "S", "R1", "R2/G1", "R3/G2",
    "G3", "M1", "M2", "P",
    "D1", "D2/N1", "D3/N2", "N3"
]

counts = np.bincount(
    pitch_classes,
    minlength=12
)

percentages = counts / counts.sum() * 100

print("\n----- Pitch Diagnostics -----")

print("Tonic:", tonic)
print("Valid frames:", valid.sum())

print(
    "Minimum pitch:",
    np.nanmin(frequencies)
)

print(
    "Maximum pitch:",
    np.nanmax(frequencies)
)

print("\n----- Swara Distribution -----")

for name, count, percentage in zip(
    SWARAS, counts, percentages
):
    print(
        f"{name:8s} | "
        f"Frames={count:5d} | "
        f"{percentage:6.2f}%"
    )

# Mohanam pitch classes

mohanam_classes = [0, 2, 4, 7, 9]

coverage = percentages[
    mohanam_classes
].sum()

print(
    "\nMohanam pitch-class coverage:",
    round(coverage, 2),
    "%"
)

histogram = extract_pitch_histogram(
    frequencies,
    tonic,
    bins=120
)

# Visualization

fig, axes = plt.subplots(
    3, 1, figsize=(15, 12)
)

axes[0].plot(
    timestamps,
    frequencies,
    linewidth=1
)

axes[0].set_title("Detected Fundamental Frequency")
axes[0].set_ylabel("Frequency (Hz)")
axes[0].set_xlabel("Time (seconds)")

axes[1].plot(
    timestamps,
    cents,
    linewidth=1.2
)

min_octave = int(
    np.floor(np.nanmin(cents) / 1200)
)

max_octave = int(
    np.floor(np.nanmax(cents) / 1200)
)

for octave in range(
    min_octave, max_octave + 1
):
    for swara in mohanam_classes:

        position = octave * 1200 + swara * 100

        axes[1].axhline(
            position,
            linestyle="--",
            alpha=0.3
        )

axes[1].set_title("Tonic-relative Pitch Contour")
axes[1].set_ylabel("Cents")
axes[1].set_xlabel("Time (seconds)")

axes[2].bar(
    np.arange(120) * 10,
    histogram,
    width=8
)

axes[2].set_xticks(
    np.arange(12) * 100,
    SWARAS,
    rotation=45
)

axes[2].set_title("Octave-folded Pitch Histogram")
axes[2].set_ylabel("Relative occupancy")

plt.tight_layout()

output_dir = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "audio_inference"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    output_dir
    / f"pitch_diagnostics_{tonic:.2f}.png"
)

plt.savefig(output_path, dpi=200)
plt.close(fig)

print("\nPlot saved:", output_path)