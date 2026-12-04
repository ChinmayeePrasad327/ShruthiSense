
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.raga_predictor import RagaPredictor


DURATIONS = [10, 30, 60]

# Require at least 2 seconds of voiced pitch.
# This is an exploratory quality threshold.

MIN_VOICED_SECONDS = 2.0

PROCESSED_DIR = (
    PROJECT_ROOT / "datasets" / "processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "short_duration"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def extract_excerpt(
    frequencies,
    timestamps,
    duration
):

    total_duration = (
        timestamps[-1] - timestamps[0]
    )

    if total_duration < duration:
        return None

    # Deterministic central excerpt.
    # No selection based on the true raga.

    midpoint = (
        timestamps[0] + timestamps[-1]
    ) / 2

    start = midpoint - duration / 2
    end = start + duration

    mask = (
        (timestamps >= start)
        & (timestamps < end)
    )

    excerpt_frequencies = frequencies[mask]
    excerpt_timestamps = timestamps[mask]

    if len(excerpt_timestamps) < 2:
        return None

    valid = (
        np.isfinite(excerpt_frequencies)
        & (excerpt_frequencies > 0)
    )

    hop = np.median(
        np.diff(excerpt_timestamps)
    )

    voiced_seconds = valid.sum() * hop

    if voiced_seconds < MIN_VOICED_SECONDS:
        return None

    return {
        "frequencies": excerpt_frequencies,
        "timestamps": excerpt_timestamps,
        "voiced_seconds": float(voiced_seconds),
        "voiced_percentage": float(
            valid.mean() * 100
        ),
        "start_time": float(start),
        "end_time": float(end)
    }


def main():

    start_time = time.perf_counter()

    metadata = pd.read_csv(
        PROCESSED_DIR / "carnatic_metadata.csv"
    )

    features = pd.read_csv(
        PROCESSED_DIR / "raga_features_v3.csv"
    )

    folds = pd.read_csv(
        PROCESSED_DIR
        / "baseline_fold_assignments.csv"
    )

    data = features.merge(
        folds,
        on=["mbid", "artist", "raga_name"],
        validate="one_to_one"
    )

    assert len(data) == 480
    assert data["mbid"].is_unique

    assert (
        data.groupby("artist")["fold"]
        .nunique()
        .max() == 1
    )

    metadata = metadata.set_index("mbid")

    predictor = RagaPredictor()

    model_template = clone(predictor.model)

    feature_columns = predictor.feature_columns

    results = []

    for fold in sorted(data["fold"].unique()):

        print("\n" + "=" * 60)
        print("Evaluating fold:", fold)

        train = data[data["fold"] != fold]
        test = data[data["fold"] == fold]

        assert not (
            set(train["artist"])
            & set(test["artist"])
        )

        X_train = train[
            feature_columns
        ].to_numpy(dtype=float)

        y_train = train[
            "raga_name"
        ].to_numpy()

        # Train exclusively on training artists.

        model = clone(model_template)

        model.fit(X_train, y_train)

        predictor.model = model
        predictor.classes = model.classes_

        print("Training recordings:", len(train))
        print("Testing recordings:", len(test))

        for row in tqdm(
            test.itertuples(index=False),
            total=len(test),
            desc=f"Fold {fold}"
        ):

            meta = metadata.loc[row.mbid]

            pitch = load_pitch_file(
                meta["pitch_path"]
            )

            tonic = load_tonic_file(
                meta["tonic_fine_path"]
            )

            frequencies = pitch["frequencies"]
            timestamps = pitch["timestamps"]

            for duration in DURATIONS:

                record = {
                    "mbid": row.mbid,
                    "artist": row.artist,
                    "actual_raga": row.raga_name,
                    "fold": fold,
                    "duration": duration
                }

                excerpt = extract_excerpt(
                    frequencies,
                    timestamps,
                    duration
                )

                if excerpt is None:

                    results.append({
                        **record,
                        "status": "insufficient_audio"
                    })

                    continue

                prediction = (
                    predictor.predict_from_pitch(
                        excerpt["frequencies"],
                        excerpt["timestamps"],
                        tonic,
                        top_k=40
                    )
                )

                ranked = prediction["predictions"]

                actual = next(
                    item for item in ranked
                    if item["raga"] == row.raga_name
                )

                diagnostics = prediction[
                    "diagnostics"
                ]

                results.append({
                    **record,
                    "status": "success",
                    "predicted_raga":
                        ranked[0]["raga"],
                    "top_score":
                        ranked[0]["score"],
                    "actual_rank":
                        actual["rank"],
                    "actual_score":
                        actual["score"],
                    "voiced_seconds":
                        excerpt["voiced_seconds"],
                    "voiced_percentage":
                        excerpt["voiced_percentage"],
                    "start_time":
                        excerpt["start_time"],
                    "end_time":
                        excerpt["end_time"],
                    "total_transitions":
                        diagnostics[
                            "total_transitions"
                        ],
                    "trigrams_20ms":
                        diagnostics[
                            "phrase_diagnostics"
                        ]["20ms"]["total_phrases"],
                    "trigrams_50ms":
                        diagnostics[
                            "phrase_diagnostics"
                        ]["50ms"]["total_phrases"]
                })

    df = pd.DataFrame(results)

    assert len(df) == 480 * len(DURATIONS)

    df.to_csv(
        OUTPUT_DIR / "excerpt_predictions.csv",
        index=False
    )

    summary = []

    for duration in DURATIONS:

        attempted = df[
            df["duration"] == duration
        ]

        valid = attempted[
            attempted["status"] == "success"
        ]

        if valid.empty:
            continue

        accuracy = accuracy_score(
            valid["actual_raga"],
            valid["predicted_raga"]
        )

        macro_f1 = f1_score(
            valid["actual_raga"],
            valid["predicted_raga"],
            labels=sorted(data["raga_name"].unique()),
            average="macro",
            zero_division=0
        )

        top3 = (
            valid["actual_rank"] <= 3
        ).mean()

        top5 = (
            valid["actual_rank"] <= 5
        ).mean()

        correct = (
            valid["actual_raga"]
            == valid["predicted_raga"]
        ).sum()

        summary.append({
            "duration": duration,
            "attempted": len(attempted),
            "evaluated": len(valid),
            "skipped":
                len(attempted) - len(valid),
            "evaluation_coverage":
                len(valid) / len(attempted),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "top3_accuracy": top3,
            "top5_accuracy": top5,
            "correct_per_attempt":
                correct / len(attempted),
            "mean_top_score":
                valid["top_score"].mean(),
            "mean_transitions":
                valid["total_transitions"].mean(),
            "mean_trigrams_20ms":
                valid["trigrams_20ms"].mean(),
            "mean_trigrams_50ms":
                valid["trigrams_50ms"].mean()
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "duration_summary.csv",
        index=False
    )

    print("\n----- Duration Evaluation -----")

    print(
        summary_df.round(4).to_string(
            index=False
        )
    )

    if not summary_df.empty:

        plt.figure(figsize=(10, 6))

        for column, label in [
            ("accuracy", "Top-1"),
            ("top3_accuracy", "Top-3"),
            ("top5_accuracy", "Top-5")
        ]:

            plt.plot(
                summary_df["duration"],
                summary_df[column] * 100,
                marker="o",
                label=label
            )

        plt.axhline(
            85.8333,
            linestyle="--",
            label="Full recording Top-1 baseline"
        )

        plt.xlabel("Excerpt duration (seconds)")
        plt.ylabel("Accuracy (%)")
        plt.title(
            "Effect of Recording Duration "
            "on Raga Recognition"
        )

        plt.ylim(0, 100)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR
            / "duration_accuracy.png",
            dpi=200
        )

        plt.close()

    print(
        "\nProcessing time:",
        round(
            time.perf_counter() - start_time,
            2
        ),
        "seconds"
    )

    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
