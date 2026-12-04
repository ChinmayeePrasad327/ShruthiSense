
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from app.core.audio_transform import transform_audio
from app.core.audio_loader import load_audio
from app.core.pitch_detector import detect_pitch
from app.core.separation_metrics import pitch_agreement


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "storage"
    / "separations"
    / "0286309bdbc24ee2af96a6f670bf8bf6"
    / "input.wav"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "audio_transform"
)

TONIC = 194.0

EXPERIMENTS = [
    ("E0_reference", 0, 1.0),
    ("E1_lower_shruti", -2, 1.0),
    ("E2_higher_shruti", 2, 1.0),
    ("E3_fine_tuning", 0.5, 1.0),
    ("E4_slow_practice", 0, 0.75),
    ("E5_fast_practice", 0, 1.5),
    ("E6_combined", 2, 0.75),
    ("E7_gamaka_practice", 0, 0.5)
]


def extract_pitch(path, frequency_ratio=1.0):

    audio = load_audio(path)

    waveform = np.asarray(
        audio["waveform"],
        dtype=float
    )

    # Preserve the original timeline.
    # Do not trim silence independently.

    waveform -= np.mean(waveform)

    peak = np.max(np.abs(waveform))

    if peak > 1e-8:
        waveform /= peak

    result = detect_pitch(
        waveform,
        audio["sample_rate"],
        fmin=100 * frequency_ratio,
        fmax=800 * frequency_ratio,
        start_time=0
    )

    frequencies = np.asarray(
        result["frequencies"],
        dtype=float
    ).copy()

    timestamps = np.asarray(
        result["timestamps"],
        dtype=float
    )

    voiced = np.asarray(
        result["voiced_flag"],
        dtype=bool
    )

    frequencies[~voiced] = np.nan

    return timestamps, frequencies


def compensate_pitch(
    original_times,
    transformed_times,
    transformed_frequencies,
    semitones,
    tempo
):

    frequency_ratio = 2 ** (
        semitones / 12
    )

    compensated_times = (
        transformed_times * tempo
    )

    compensated_frequencies = (
        transformed_frequencies
        / frequency_ratio
    )

    # Align each original timestamp with its
    # nearest compensated transformed frame.

    right = np.searchsorted(
        compensated_times,
        original_times
    )

    right = np.clip(
        right,
        0,
        len(compensated_times) - 1
    )

    left = np.clip(
        right - 1,
        0,
        len(compensated_times) - 1
    )

    left_distance = np.abs(
        original_times
        - compensated_times[left]
    )

    right_distance = np.abs(
        original_times
        - compensated_times[right]
    )

    nearest = np.where(
        left_distance <= right_distance,
        left,
        right
    )

    aligned = compensated_frequencies[
        nearest
    ].copy()

    hop = np.median(
        np.diff(compensated_times)
    )

    distance = np.abs(
        original_times
        - compensated_times[nearest]
    )

    # Avoid matching distant frames.

    aligned[distance > 0.51 * hop] = np.nan

    return aligned


def save_contour_plot(
    name,
    timestamps,
    reference,
    compensated
):

    fig, ax = plt.subplots(
        figsize=(13, 5)
    )

    ax.plot(
        timestamps,
        reference,
        label="Original pitch",
        linewidth=1.5
    )

    ax.plot(
        timestamps,
        compensated,
        label="Compensated transformed pitch",
        linewidth=1.0,
        alpha=0.75
    )

    ax.set_xlabel("Original time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(name)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{name}_contour.png",
        dpi=150
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    audio, sr = sf.read(
        INPUT_PATH,
        dtype="float32",
        always_2d=True
    )

    original_duration = len(audio) / sr

    print("Original duration:", original_duration)
    print("Sample rate:", sr)
    print("Channels:", audio.shape[1])

    print("\nExtracting reference pitch...")

    ref_times, ref_pitch = extract_pitch(
        INPUT_PATH
    )

    records = []

    for name, semitones, tempo in EXPERIMENTS:

        print(f"\n{'=' * 45}")
        print(name)
        print(f"{'=' * 45}")

        start = perf_counter()

        result = transform_audio(
            audio,
            sr,
            semitones=semitones,
            tempo=tempo
        )

        processing_time = (
            perf_counter() - start
        )

        output_path = (
            OUTPUT_DIR / f"{name}.wav"
        )

        sf.write(
            output_path,
            result["waveform"],
            sr,
            subtype="FLOAT"
        )

        frequency_ratio = 2 ** (
            semitones / 12
        )

        transformed_times, transformed_pitch = (
            extract_pitch(
                output_path,
                frequency_ratio
            )
        )

        compensated = compensate_pitch(
            ref_times,
            transformed_times,
            transformed_pitch,
            semitones,
            tempo
        )

        metrics = pitch_agreement(
            ref_pitch,
            compensated
        )

        expected_duration = (
            original_duration / tempo
        )

        duration_error = abs(
            result["transformed_duration"]
            - expected_duration
        )

        record = {
            "experiment": name,
            "semitones": semitones,
            "tempo": tempo,

            "expected_tonic":
                TONIC * frequency_ratio,

            "expected_duration":
                expected_duration,

            "actual_duration":
                result["transformed_duration"],

            "duration_error_ms":
                duration_error * 1000,

            "pitch_agreement":
                metrics["raw_pitch_accuracy"],

            "chroma_agreement":
                metrics["raw_chroma_accuracy"],

            "voiced_recall":
                metrics["voiced_recall"],

            "false_voiced_rate":
                metrics["false_voiced_rate"],

            "median_pitch_error_cents":
                metrics["median_absolute_error_cents"],

            "processing_seconds":
                processing_time,

            "output_peak":
                result["output_peak"],

            "applied_gain":
                result["applied_gain"]
        }

        records.append(record)

        save_contour_plot(
            name,
            ref_times,
            ref_pitch,
            compensated
        )

        print(
            "Expected tonic:",
            round(record["expected_tonic"], 3)
        )

        print(
            "Actual duration:",
            round(record["actual_duration"], 4)
        )

        print(
            "Pitch agreement:",
            round(record["pitch_agreement"], 2),
            "%"
        )

        print(
            "Median pitch error:",
            record["median_pitch_error_cents"]
        )

        print(
            "Processing time:",
            round(processing_time, 3),
            "seconds"
        )

        pd.DataFrame(records).to_csv(
            OUTPUT_DIR / "transformation_results.csv",
            index=False
        )

    df = pd.DataFrame(records)

    columns = [
        "experiment",
        "semitones",
        "tempo",
        "expected_tonic",
        "actual_duration",
        "pitch_agreement",
        "chroma_agreement",
        "median_pitch_error_cents",
        "processing_seconds"
    ]

    print("\n----- FINAL RESULTS -----")

    print(
        df[columns].round(3).to_string(
            index=False
        )
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(
        df["experiment"],
        df["pitch_agreement"]
    )

    ax.set_ylabel("Pitch agreement (%)")
    ax.set_ylim(0, 105)

    ax.set_title(
        "Melodic Preservation After Audio Transformation"
    )

    ax.tick_params(
        axis="x",
        labelrotation=35
    )

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "transformation_comparison.png",
        dpi=150
    )

    plt.close(fig)

    print("\nAll experiments completed.")
    print("Saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
