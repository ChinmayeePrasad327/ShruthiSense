
from pathlib import Path
import json

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from app.services.separation_service import (
    SeparationService
)

from app.core.separation_metrics import (
    si_sdr,
    reconstruction_error,
    pitch_agreement
)

from app.core.audio_loader import load_audio
from app.core.pitch_detector import detect_pitch
from app.core.serialization import to_json_safe


ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = ROOT.parent

MIXTURE_ROOT = (
    ROOT / "samples"
    / "controlled"
    / "mixtures"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "controlled_separation"
)

RATIOS_DB = [10, 0, -5]


def read_signal(path):

    signal, sr = sf.read(
        path,
        always_2d=True,
        dtype="float64"
    )

    if not np.isfinite(signal).all():
        raise ValueError(
            f"Invalid signal: {path}"
        )

    return signal, sr


def extract_pitch(path):

    audio = load_audio(path)

    waveform = np.asarray(
        audio["waveform"],
        dtype=float
    )

    # Do not trim silence independently.
    # All signals must retain their time alignment.

    waveform = waveform - np.mean(waveform)

    peak = np.max(np.abs(waveform))

    if peak > 1e-8:
        waveform = waveform / peak

    pitch = detect_pitch(
        waveform,
        audio["sample_rate"],
        fmin=100,
        fmax=800,
        start_time=0
    )

    frequencies = np.asarray(
        pitch["frequencies"],
        dtype=float
    ).copy()

    voiced = np.asarray(
        pitch["voiced_flag"],
        dtype=bool
    )

    frequencies[~voiced] = np.nan

    timestamps = np.asarray(
        pitch["timestamps"],
        dtype=float
    )

    return timestamps, frequencies


def compare_pitch(reference_path, estimate_path):

    ref_t, ref_f = extract_pitch(reference_path)

    est_t, est_f = extract_pitch(estimate_path)

    if ref_t.shape != est_t.shape:
        raise ValueError(
            "Pitch frame counts differ."
        )

    if not np.allclose(
        ref_t, est_t, atol=1e-6
    ):
        raise ValueError(
            "Pitch timestamps are not aligned."
        )

    return pitch_agreement(ref_f, est_f)


def evaluate_experiment(service, ratio):

    experiment_dir = (
        MIXTURE_ROOT
        / f"ratio_{ratio:+d}db"
    )

    mixture_path = (
        experiment_dir / "mixture.wav"
    )

    vocal_reference_path = (
        experiment_dir / "reference_vocals.wav"
    )

    accompaniment_reference_path = (
        experiment_dir
        / "reference_accompaniment.wav"
    )

    mixture, sr = read_signal(mixture_path)

    ref_vocals, vocal_sr = read_signal(
        vocal_reference_path
    )

    ref_accompaniment, accompaniment_sr = (
        read_signal(accompaniment_reference_path)
    )

    assert sr == vocal_sr == accompaniment_sr

    assert (
        mixture.shape
        == ref_vocals.shape
        == ref_accompaniment.shape
    )

    reference_reconstruction = (
        reconstruction_error(
            mixture,
            ref_vocals,
            ref_accompaniment
        )
    )

    assert (
        reference_reconstruction["relative_error"]
        < 1e-6
    )

    print(f"\n{'=' * 50}")
    print(f"Experiment: {ratio:+d} dB")
    print(f"{'=' * 50}")

    result = service.separate(mixture_path)

    estimated_vocal_path = Path(
        result["stems"]["vocals"]["path"]
    )

    estimated_accompaniment_path = Path(
        result["stems"]["accompaniment"]["path"]
    )

    est_vocals, est_vocal_sr = read_signal(
        estimated_vocal_path
    )

    est_accompaniment, est_accompaniment_sr = (
        read_signal(
            estimated_accompaniment_path
        )
    )

    assert (
        sr
        == est_vocal_sr
        == est_accompaniment_sr
    )

    assert (
        mixture.shape
        == est_vocals.shape
        == est_accompaniment.shape
    )

    # Vocal separation metrics

    vocal_baseline = si_sdr(
        ref_vocals, mixture
    )

    vocal_separated = si_sdr(
        ref_vocals, est_vocals
    )

    vocal_improvement = (
        vocal_separated - vocal_baseline
    )

    # Accompaniment separation metrics

    accompaniment_baseline = si_sdr(
        ref_accompaniment, mixture
    )

    accompaniment_separated = si_sdr(
        ref_accompaniment,
        est_accompaniment
    )

    accompaniment_improvement = (
        accompaniment_separated
        - accompaniment_baseline
    )

    reconstruction = reconstruction_error(
        mixture,
        est_vocals,
        est_accompaniment
    )

    print("Evaluating mixture pitch...")

    mixture_pitch = compare_pitch(
        vocal_reference_path,
        mixture_path
    )

    print("Evaluating separated vocal pitch...")

    separated_pitch = compare_pitch(
        vocal_reference_path,
        estimated_vocal_path
    )

    duration = len(mixture) / sr

    total_time = result[
        "timings"
    ]["total_seconds"]

    record = {
        "ratio_db": ratio,
        "job_id": result["job_id"],

        "vocal_baseline_si_sdr":
            vocal_baseline,

        "vocal_separated_si_sdr":
            vocal_separated,

        "vocal_si_sdri":
            vocal_improvement,

        "accompaniment_baseline_si_sdr":
            accompaniment_baseline,

        "accompaniment_separated_si_sdr":
            accompaniment_separated,

        "accompaniment_si_sdri":
            accompaniment_improvement,

        "reconstruction_error_percentage":
            reconstruction["error_percentage"],

        "mixture_pitch_accuracy":
            mixture_pitch["raw_pitch_accuracy"],

        "separated_pitch_accuracy":
            separated_pitch["raw_pitch_accuracy"],

        "pitch_accuracy_improvement": (
            separated_pitch["raw_pitch_accuracy"]
            - mixture_pitch["raw_pitch_accuracy"]
        ),

        "mixture_chroma_accuracy":
            mixture_pitch["raw_chroma_accuracy"],

        "separated_chroma_accuracy":
            separated_pitch["raw_chroma_accuracy"],

        "mixture_voiced_recall":
            mixture_pitch["voiced_recall"],

        "separated_voiced_recall":
            separated_pitch["voiced_recall"],

        "mixture_false_voiced_rate":
            mixture_pitch["false_voiced_rate"],

        "separated_false_voiced_rate":
            separated_pitch["false_voiced_rate"],

        "mixture_median_pitch_error":
            mixture_pitch[
                "median_absolute_error_cents"
            ],

        "separated_median_pitch_error":
            separated_pitch[
                "median_absolute_error_cents"
            ],

        "processing_seconds": total_time,

        "real_time_factor":
            total_time / duration
    }

    print(
        f"Vocal SI-SDR improvement: "
        f"{vocal_improvement:.2f} dB"
    )

    print(
        f"Accompaniment SI-SDR improvement: "
        f"{accompaniment_improvement:.2f} dB"
    )

    print(
        f"Pitch agreement before separation: "
        f"{record['mixture_pitch_accuracy']:.2f}%"
    )

    print(
        f"Pitch agreement after separation: "
        f"{record['separated_pitch_accuracy']:.2f}%"
    )

    return record


def generate_plots(df):

    labels = [
        f"{r:+d} dB"
        for r in df["ratio_db"]
    ]

    x = np.arange(len(df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        df["vocal_si_sdri"],
        width,
        label="Vocals"
    )

    ax.bar(
        x + width / 2,
        df["accompaniment_si_sdri"],
        width,
        label="Accompaniment"
    )

    ax.axhline(0, color="black", linewidth=1)

    ax.set_xticks(x, labels)

    ax.set_ylabel("SI-SDR improvement (dB)")

    ax.set_xlabel(
        "Vocal-to-accompaniment ratio"
    )

    ax.set_title(
        "Controlled Source Separation Performance"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "si_sdri_comparison.png",
        dpi=150
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        df["mixture_pitch_accuracy"],
        width,
        label="Original mixture"
    )

    ax.bar(
        x + width / 2,
        df["separated_pitch_accuracy"],
        width,
        label="Separated vocals"
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel("Pitch agreement (%)")

    ax.set_ylim(0, 105)

    ax.set_title(
        "Downstream Pitch Preservation"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "pitch_accuracy_comparison.png",
        dpi=150
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    service = SeparationService(
        model_name="htdemucs",
        device="cpu"
    )

    records = []

    for ratio in RATIOS_DB:

        record = evaluate_experiment(
            service, ratio
        )

        records.append(record)

        # Save intermediate results after each run.

        pd.DataFrame(records).to_csv(
            OUTPUT_DIR / "separation_results.csv",
            index=False
        )

        (OUTPUT_DIR / "separation_results.json").write_text(
            json.dumps(
                to_json_safe(records),
                indent=2,
                allow_nan=False
            ),
            encoding="utf-8"
        )

    df = pd.DataFrame(records)

    columns = [
        "ratio_db",
        "vocal_baseline_si_sdr",
        "vocal_separated_si_sdr",
        "vocal_si_sdri",
        "accompaniment_si_sdri",
        "mixture_pitch_accuracy",
        "separated_pitch_accuracy",
        "pitch_accuracy_improvement",
        "real_time_factor"
    ]

    print("\n----- FINAL RESULTS -----")

    print(
        df[columns].round(3).to_string(
            index=False
        )
    )

    generate_plots(df)

    print("\nAll experiments completed.")
    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
