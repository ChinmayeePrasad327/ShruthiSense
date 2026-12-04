import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.melodic_features import (
    extract_transition_features
)

from app.ml.phrase_features import (
    extract_phrase_features
)


processed_dir = PROJECT_ROOT / "datasets" / "processed"

evaluation_dir = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "segmentation"
)

evaluation_dir.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv(
    processed_dir / "carnatic_metadata.csv"
)

selected_ragas = [
    "Mōhanaṁ",
    "Madhyamāvati",
    "Śrī",
    "Kānaḍa",
    "Yadukula kāṁbōji"
]

thresholds = [
    0.020,
    0.030,
    0.040,
    0.050,
    0.075,
    0.100
]

records = []

start_time = time.perf_counter()

for raga in selected_ragas:

    rows = metadata[
        metadata["raga_name"] == raga
    ]

    if rows.empty:
        raise ValueError(f"Missing raga: {raga}")

    row = rows.iloc[0]

    pitch = load_pitch_file(row["pitch_path"])

    tonic = load_tonic_file(
        row["tonic_fine_path"]
    )

    frequencies = pitch["frequencies"]
    timestamps = pitch["timestamps"]

    duration_minutes = (
        timestamps[-1] - timestamps[0]
    ) / 60

    print(f"\n----- {raga} -----")

    for threshold in thresholds:

        transitions = extract_transition_features(
            frequencies,
            timestamps,
            tonic,
            min_duration=threshold
        )

        phrases = extract_phrase_features(
            frequencies,
            timestamps,
            tonic,
            n=3,
            min_duration=threshold
        )

        accepted = len(transitions["segments"])

        total_phrases = phrases["total_phrases"]

        unique_phrases = phrases["unique_phrases"]

        sequence_count = phrases["sequence_count"]

        vector = phrases["feature_vector"]

        sparsity = (
            1 - np.count_nonzero(vector) / len(vector)
        ) * 100

        # Average number of accepted segments
        # in each contiguous sequence

        average_sequence_length = (
            accepted / sequence_count
            if sequence_count > 0 else 0
        )

        # Proportion of A-B-A trigrams

        oscillatory_count = sum(
            count
            for phrase, count in phrases["counts"].items()
            if phrase[0] == phrase[2]
            and phrase[0] != phrase[1]
        )

        oscillatory_ratio = (
            oscillatory_count / total_phrases
            if total_phrases > 0 else 0
        )

        # Recover total transition count
        # from the bigram extractor

        bigrams = extract_phrase_features(
            frequencies,
            timestamps,
            tonic,
            n=2,
            min_duration=threshold
        )

        assert np.allclose(
            transitions["feature_vector"],
            bigrams["feature_vector"]
        ), "Bigram consistency failure"

        record = {
            "mbid": row["mbid"],
            "raga_name": raga,
            "recording": row["recording"],
            "threshold_ms": threshold * 1000,
            "duration_minutes": duration_minutes,
            "accepted_segments": accepted,
            "total_transitions": bigrams["total_phrases"],
            "total_trigrams": total_phrases,
            "unique_trigrams": unique_phrases,
            "trigrams_per_minute": (
                total_phrases / duration_minutes
            ),
            "sequence_count": sequence_count,
            "average_sequence_length": (
                average_sequence_length
            ),
            "longest_sequence": (
                phrases["longest_sequence"]
            ),
            "sparsity_percentage": sparsity,
            "aba_ratio": oscillatory_ratio
        }

        records.append(record)

        print(
            f"{threshold * 1000:5.0f} ms | "
            f"Segments={accepted:5d} | "
            f"Trigrams={total_phrases:5d} | "
            f"Unique={unique_phrases:4d} | "
            f"Avg sequence={average_sequence_length:.2f} | "
            f"ABA={oscillatory_ratio:.2%}"
        )


results = pd.DataFrame(records)

results.to_csv(
    evaluation_dir / "segmentation_sensitivity.csv",
    index=False
)

summary = (
    results.groupby("threshold_ms")
    .agg(
        mean_segments=("accepted_segments", "mean"),
        mean_trigrams=("total_trigrams", "mean"),
        mean_unique=("unique_trigrams", "mean"),
        mean_trigrams_per_minute=(
            "trigrams_per_minute", "mean"
        ),
        mean_sequence_length=(
            "average_sequence_length", "mean"
        ),
        mean_sparsity=(
            "sparsity_percentage", "mean"
        ),
        mean_aba_ratio=("aba_ratio", "mean")
    )
    .reset_index()
)

print("\n----- Threshold Comparison -----")

print(summary.round(3).to_string(index=False))

summary.to_csv(
    evaluation_dir / "threshold_summary.csv",
    index=False
)

metrics = {
    "trigrams_per_minute": "Trigrams per minute",
    "unique_trigrams": "Unique trigrams",
    "average_sequence_length": "Average sequence length",
    "aba_ratio": "A-B-A trigram proportion"
}

for metric, ylabel in metrics.items():

    fig, ax = plt.subplots(figsize=(10, 6))

    for raga, group in results.groupby("raga_name"):

        group = group.sort_values("threshold_ms")

        ax.plot(
            group["threshold_ms"],
            group[metric],
            marker="o",
            label=raga
        )

    ax.set_xlabel("Minimum segment duration (ms)")
    ax.set_ylabel(ylabel)

    ax.set_title(
        f"Segmentation Sensitivity: {ylabel}"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        evaluation_dir / f"{metric}.png",
        dpi=200
    )

    plt.close(fig)

elapsed = time.perf_counter() - start_time

print("\n----- Analysis Completed -----")
print("Experiments:", len(results))
print("Processing time:", round(elapsed, 2), "seconds")
print("Results saved:", evaluation_dir)