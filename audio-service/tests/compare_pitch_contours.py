import argparse

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def analyze_pitch(path):

    audio = load_audio(path)

    processed = preprocess_audio(
        audio["waveform"],
        audio["sample_rate"]
    )

    pitch = detect_pitch(
        processed["waveform"],
        processed["sample_rate"],
        fmin=100,
        fmax=800,
        start_time=processed["start_time"]
    )

    frequencies = np.asarray(
        pitch["frequencies"],
        dtype=float
    )

    timestamps = np.asarray(
        pitch["timestamps"],
        dtype=float
    )

    voiced = np.asarray(
        pitch["voiced_flag"],
        dtype=bool
    )

    frequencies[~voiced] = np.nan

    return timestamps, frequencies


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("job_id")

    parser.add_argument(
        "--tonic",
        type=float,
        required=True
    )

    args = parser.parse_args()

    if args.tonic <= 0:
        raise ValueError("Tonic must be positive.")

    job_dir = (
        PROJECT_ROOT
        / "storage"
        / "separations"
        / args.job_id
    )

    original_path = job_dir / "input.wav"

    vocal_path = (
        job_dir
        / "htdemucs"
        / "input"
        / "vocals.wav"
    )

    print("Analyzing original pitch contour...")

    original_t, original_f = analyze_pitch(
        original_path
    )

    print("Analyzing separated pitch contour...")

    vocal_t, vocal_f = analyze_pitch(
        vocal_path
    )

    # Expected Mohanam exercise frequencies

    semitones = [0, 2, 4, 7, 9, 12]

    expected = args.tonic * (
        2 ** (np.array(semitones) / 12)
    )

    upper_limit = expected[-1] * 2 ** (100 / 1200)

    print("\n----- Pitch Range Analysis -----")

    for name, times, frequencies in [
        ("Original", original_t, original_f),
        ("Separated", vocal_t, vocal_f)
    ]:

        valid = np.isfinite(frequencies)

        outliers = (
            valid
            & (frequencies > upper_limit)
        )

        print(f"\n{name}")

        print("Voiced frames:", valid.sum())

        print(
            "Maximum frequency:",
            np.nanmax(frequencies)
        )

        print(
            "Above expected upper range:",
            outliers.sum()
        )

        print(
            "Out-of-range percentage:",
            100 * outliers.sum() / max(valid.sum(), 1)
        )

        print("\nFirst 20 out-of-range frames:")

        for t, f in zip(
            times[outliers][:20],
            frequencies[outliers][:20]
        ):
            print(f"{t:.4f}s : {f:.2f} Hz")

    # Plot comparison

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 11),
        sharex=True
    )

    axes[0].plot(
        original_t,
        original_f,
        label="Original",
        color="royalblue"
    )

    axes[0].set_title(
        "Original Audio Pitch Contour"
    )

    axes[1].plot(
        vocal_t,
        vocal_f,
        label="Separated vocals",
        color="darkorange"
    )

    axes[1].set_title(
        "Separated Vocal Pitch Contour"
    )

    axes[2].plot(
        original_t,
        original_f,
        alpha=0.8,
        label="Original"
    )

    axes[2].plot(
        vocal_t,
        vocal_f,
        alpha=0.7,
        label="Separated vocals"
    )

    axes[2].set_title(
        "Original vs Separated Pitch"
    )

    for ax in axes:

        for frequency in expected:

            ax.axhline(
                frequency,
                linestyle="--",
                alpha=0.25,
                color="gray"
            )

        ax.axhline(
            upper_limit,
            linestyle=":",
            color="red",
            alpha=0.6,
            label="Upper range + 100 cents"
        )

        ax.set_ylabel("Frequency (Hz)")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (seconds)")

    output_dir = (
        PROJECT_ROOT
        / "research"
        / "evaluation"
        / "separation_analysis"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / f"{args.job_id}_pitch_comparison.png"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150
    )

    plt.close(fig)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()