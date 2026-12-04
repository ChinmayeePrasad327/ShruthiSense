
import argparse
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch

from app.ml.raga_predictor import RagaPredictor
from app.ml.dataset_loader import PROJECT_ROOT


parser = argparse.ArgumentParser()

parser.add_argument("audio_path")

args = parser.parse_args()

output_dir = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "pitch_sensitivity"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# Load and preprocess only once

audio = load_audio(args.audio_path)

processed = preprocess_audio(
    audio["waveform"],
    audio["sample_rate"]
)

predictor = RagaPredictor()

# Experimental configurations

configurations = [
    {
        "name": "original",
        "fmin": 65,
        "fmax": 1500
    },
    {
        "name": "moderate",
        "fmin": 100,
        "fmax": 800
    },
    {
        "name": "restricted",
        "fmin": 130,
        "fmax": 500
    }
]

tonics = [
    189.23,
    192.0,
    194.0,
    196.0,
    198.0
]

MOHANAM_CLASSES = [0, 2, 4, 7, 9]

results = []

fig, axes = plt.subplots(
    len(configurations),
    1,
    figsize=(15, 10),
    sharex=True,
    sharey=True
)

for ax, config in zip(axes, configurations):

    print("\n" + "=" * 60)

    print("Configuration:", config["name"])
    print("Minimum frequency:", config["fmin"])
    print("Maximum frequency:", config["fmax"])

    start_time = time.perf_counter()

    pitch = detect_pitch(
        processed["waveform"],
        processed["sample_rate"],
        fmin=config["fmin"],
        fmax=config["fmax"],
        start_time=processed["start_time"]
    )

    elapsed = time.perf_counter() - start_time

    frequencies = np.asarray(
        pitch["frequencies"],
        dtype=float
    ).copy()

    timestamps = np.asarray(
        pitch["timestamps"],
        dtype=float
    )

    voiced = np.asarray(
        pitch["voiced_flag"],
        dtype=bool
    )

    valid = (
        voiced
        & np.isfinite(frequencies)
        & (frequencies > 0)
    )

    frequencies[~valid] = np.nan

    if not valid.any():
        print("No valid pitch detected")
        continue

    print(
        "Voiced coverage:",
        round(valid.mean() * 100, 2),
        "%"
    )

    print(
        "Detected pitch range:",
        round(np.nanmin(frequencies), 2),
        "-",
        round(np.nanmax(frequencies), 2)
    )

    print(
        "Pitch detection time:",
        round(elapsed, 3),
        "seconds"
    )

    ax.plot(
        timestamps,
        frequencies,
        linewidth=1.2
    )

    ax.set_title(
        f'{config["name"]}: '
        f'{config["fmin"]}-{config["fmax"]} Hz'
    )

    ax.set_ylabel("Frequency (Hz)")
    ax.grid(alpha=0.2)

    for tonic in tonics:

        cents = (
            1200
            * np.log2(frequencies[valid] / tonic)
        )

        pitch_classes = (
            np.rint(cents / 100)
            .astype(int) % 12
        )

        coverage = float(
            np.isin(
                pitch_classes,
                MOHANAM_CLASSES
            ).mean() * 100
        )

        prediction = predictor.predict_from_pitch(
            frequencies,
            timestamps,
            tonic,
            top_k=40
        )

        ranked = prediction["predictions"]

        mohanam = next(
            (
                item for item in ranked
                if item["raga"] == "Mōhanaṁ"
            ),
            None
        )

        if mohanam is None:
            raise RuntimeError(
                "Mohanam missing from model classes"
            )

        top = ranked[0]

        record = {
            "configuration": config["name"],
            "fmin": config["fmin"],
            "fmax": config["fmax"],
            "tonic": tonic,
            "voiced_percentage":
                valid.mean() * 100,
            "minimum_pitch":
                np.nanmin(frequencies),
            "maximum_pitch":
                np.nanmax(frequencies),
            "mohanam_coverage": coverage,
            "predicted_raga": top["raga"],
            "top_score": top["score_percentage"],
            "mohanam_rank": mohanam["rank"],
            "mohanam_score":
                mohanam["score_percentage"],
            "total_transitions":
                prediction["diagnostics"]
                ["total_transitions"],
            "trigrams_20ms":
                prediction["diagnostics"]
                ["phrase_diagnostics"]
                ["20ms"]["total_phrases"],
            "trigrams_50ms":
                prediction["diagnostics"]
                ["phrase_diagnostics"]
                ["50ms"]["total_phrases"]
        }

        results.append(record)

        print(
            f"\nTonic={tonic:.2f} Hz | "
            f"Coverage={coverage:.2f}% | "
            f"Prediction={top['raga']} | "
            f"Mohanam rank={mohanam['rank']} | "
            f"Score={mohanam['score_percentage']:.2f}%"
        )

axes[-1].set_xlabel("Time (seconds)")

plt.tight_layout()

plt.savefig(
    output_dir / "pitch_range_comparison.png",
    dpi=200
)

plt.close(fig)

df = pd.DataFrame(results)

df.to_csv(
    output_dir / "pitch_sensitivity_results.csv",
    index=False
)

print("\n----- Experiment Summary -----")

columns = [
    "configuration",
    "tonic",
    "voiced_percentage",
    "mohanam_coverage",
    "predicted_raga",
    "top_score",
    "mohanam_rank",
    "mohanam_score"
]

print(
    df[columns]
    .round(2)
    .to_string(index=False)
)

print("\nResults saved:", output_dir)
