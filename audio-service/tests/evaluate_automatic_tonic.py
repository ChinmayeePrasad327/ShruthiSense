
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.core.automatic_tonic import (
    estimate_tonic_candidates
)


DATA_DIR = PROJECT_ROOT / "datasets" / "processed"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "automatic_tonic"
)

TOLERANCES = [10, 25, 50]


def octave_independent_error(
    estimated,
    reference
):

    cents = 1200 * np.log2(
        estimated / reference
    )

    return abs(
        (cents + 600) % 1200 - 600
    )


def candidate_error(candidate, reference):

    return min(

        octave_independent_error(
            frequency,
            reference
        )

        for frequency in
        candidate["frequency_options"]
    )


def evaluate_recording(row):

    start = perf_counter()

    pitch = load_pitch_file(
        row["pitch_path"]
    )

    reference = load_tonic_file(
        row["tonic_fine_path"]
    )

    result = estimate_tonic_candidates(
        pitch["frequencies"],
        top_k=5
    )

    record = {
        "mbid": row["mbid"],
        "artist": row["artist"],
        "raga_name": row["raga_name"],
        "recording": row["recording"],
        "reference_tonic": reference,
        "status": result["status"],
        "valid_frames": result["valid_frames"]
    }

    candidates = result["candidates"]

    if not candidates:

        record["elapsed_seconds"] = (
            perf_counter() - start
        )

        return record

    errors = [
        candidate_error(candidate, reference)
        for candidate in candidates
    ]

    record.update({

        "top1_error": errors[0],

        "top3_error": min(errors[:3]),

        "top5_error": min(errors[:5]),

        "top1_score":
            candidates[0]["score"],

        "score_margin":
            result["score_margin"],

        "candidate_count":
            len(candidates),

        "leading_frequency_options":
            str(candidates[0]["frequency_options"]),

        "best_candidate_rank":
            int(np.argmin(errors)) + 1,

        "elapsed_seconds":
            perf_counter() - start
    })

    for tolerance in TOLERANCES:

        for k in [1, 3, 5]:

            record[f"top{k}_within_{tolerance}"] = (
                min(errors[:k]) <= tolerance
            )

    return record


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = pd.read_csv(
        DATA_DIR / "carnatic_metadata.csv"
    )

    assert len(metadata) == 480

    assert metadata["mbid"].is_unique

    records = []

    start = perf_counter()

    for _, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc="Evaluating tonic"
    ):

        try:

            record = evaluate_recording(row)

        except Exception as exc:

            record = {
                "mbid": row["mbid"],
                "artist": row["artist"],
                "raga_name": row["raga_name"],
                "recording": row["recording"],
                "status": "error",
                "error_message": str(exc)
            }

        records.append(record)

    results = pd.DataFrame(records)

    results.to_csv(
        OUTPUT_DIR / "tonic_predictions.csv",
        index=False
    )

    successful = results[
        results["status"] == "success"
    ].copy()

    total = len(results)
    evaluated = len(successful)

    print("\n----- Evaluation Coverage -----")

    print("Total recordings:", total)
    print("Successful:", evaluated)
    print("Unsuccessful:", total - evaluated)

    print(
        "Coverage:",
        round(evaluated / total * 100, 2),
        "%"
    )

    if evaluated == 0:

        raise RuntimeError(
            "No successful tonic estimations."
        )

    summary = []

    for tolerance in TOLERANCES:

        for k in [1, 3, 5]:

            column = (
                f"top{k}_within_{tolerance}"
            )

            correct = int(
                successful[column].sum()
            )

            summary.append({

                "tolerance_cents": tolerance,

                "top_k": k,

                "correct": correct,

                "evaluated": evaluated,

                "accuracy":
                    correct / evaluated,

                "correct_per_attempt":
                    correct / total
            })

    summary = pd.DataFrame(summary)

    summary.to_csv(
        OUTPUT_DIR / "tonic_accuracy_summary.csv",
        index=False
    )

    print("\n----- Accuracy Summary -----")

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\n----- Error Statistics -----")

    for k in [1, 3, 5]:

        errors = successful[
            f"top{k}_error"
        ]

        print(f"\nTop-{k}")

        print(
            "Mean error:",
            round(errors.mean(), 3)
        )

        print(
            "Median error:",
            round(errors.median(), 3)
        )

        print(
            "90th percentile:",
            round(errors.quantile(0.90), 3)
        )

    # Raga-wise performance at 25 cents.

    per_raga = (
        successful.groupby("raga_name")
        .agg(
            recordings=("mbid", "count"),
            top1_accuracy=(
                "top1_within_25", "mean"
            ),
            top3_accuracy=(
                "top3_within_25", "mean"
            ),
            mean_error=(
                "top1_error", "mean"
            )
        )
        .sort_values("top1_accuracy")
    )

    per_raga.to_csv(
        OUTPUT_DIR / "per_raga_tonic_accuracy.csv"
    )

    print("\n----- Most Difficult Ragas -----")

    print(
        per_raga.head(10).round(4)
    )

    # Analyze the score margin.

    margin_results = successful.dropna(
        subset=["score_margin"]
    )

    margin_summary = (
        margin_results
        .groupby("top1_within_25")["score_margin"]
        .agg(["count", "mean", "median"])
    )

    margin_summary.to_csv(
        OUTPUT_DIR / "score_margin_analysis.csv"
    )

    print("\n----- Score Margin Analysis -----")

    print(margin_summary.round(4))

    # Accuracy comparison plot.

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for k in [1, 3, 5]:

        subset = summary[
            summary["top_k"] == k
        ]

        ax.plot(
            subset["tolerance_cents"],
            subset["accuracy"] * 100,
            marker="o",
            label=f"Top-{k}"
        )

    ax.set_xlabel("Tolerance (cents)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "Automatic Tonic Estimation Accuracy"
    )

    ax.set_xticks(TOLERANCES)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "tonic_accuracy.png",
        dpi=160
    )

    plt.close(fig)

    # Distribution of leading candidate errors.

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.hist(
        successful["top1_error"],
        bins=np.arange(0, 625, 25),
        edgecolor="black"
    )

    ax.set_xlabel(
        "Octave-independent error (cents)"
    )

    ax.set_ylabel("Number of recordings")

    ax.set_title(
        "Top-1 Tonic Error Distribution"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "tonic_error_distribution.png",
        dpi=160
    )

    plt.close(fig)

    print(
        "\nTotal evaluation time:",
        round(perf_counter() - start, 2),
        "seconds"
    )

    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
