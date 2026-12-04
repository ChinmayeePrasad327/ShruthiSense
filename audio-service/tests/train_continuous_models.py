
import time
import hashlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.feature_selection import (
    VarianceThreshold
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.continuous_features import FEATURE_NAMES


processed_dir = (
    PROJECT_ROOT / "datasets" / "processed"
)

models_dir = PROJECT_ROOT / "models"

evaluation_dir = (
    PROJECT_ROOT / "research" / "evaluation"
)

output_dir = evaluation_dir / "continuous_v4"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

df = pd.read_csv(
    processed_dir / "raga_features_v4.csv"
)

fold_path = (
    processed_dir / "baseline_fold_assignments.csv"
)

checksum = hashlib.sha256(
    fold_path.read_bytes()
).hexdigest()

expected_checksum = (
    "0cf6326f6f1a7f380db81efc18a960f33196"
    "c6587dbbc956490581404461c9f1"
)

assert checksum == expected_checksum

folds = pd.read_csv(fold_path)

assert set(df["mbid"]) == set(folds["mbid"])

df = df.merge(
    folds[["mbid", "artist", "raga_name", "fold"]],
    on=["mbid", "artist", "raga_name"],
    how="inner",
    sort=False,
    validate="one_to_one"
)

assert len(df) == 480
assert df["mbid"].is_unique

assert (
    df.groupby("artist")["fold"]
    .nunique().max() == 1
)

histogram = sorted([
    c for c in df.columns
    if c.startswith("pitch_bin_")
])

bigrams = sorted([
    c for c in df.columns
    if c.startswith("transition_")
])

trigrams_20 = sorted([
    c for c in df.columns
    if c.startswith("trigram_20ms_")
])

trigrams_50 = sorted([
    c for c in df.columns
    if c.startswith("trigram_50ms_")
])

continuous = list(FEATURE_NAMES)

assert len(histogram) == 120
assert len(bigrams) == 144
assert len(trigrams_20) == 1728
assert len(trigrams_50) == 1728
assert len(continuous) == 60

v2_features = histogram + bigrams

v3_features = (
    v2_features
    + trigrams_20
    + trigrams_50
)

experiments = {
    "E5c_baseline": v3_features,

    "E6_continuous":
        continuous,

    "E7_histogram_continuous":
        histogram + continuous,

    "E8_compact_hybrid":
        v2_features + continuous,

    "E9_full_hybrid":
        v3_features + continuous
}

baseline_artifact = joblib.load(
    models_dir
    / "raga_rf_E5c_multiresolution.joblib"
)

template = baseline_artifact["model"]

# Reuse the complete V3 pipeline.
# clone() removes previously fitted state.

assert isinstance(template, Pipeline)

y = df["raga_name"].to_numpy()

groups = df["artist"].to_numpy()

fold_values = df["fold"].to_numpy()

classes = np.unique(y)

assert len(classes) == 40

summary = []
fold_results = []

start_time = time.perf_counter()


for experiment_name, columns in experiments.items():

    print(f"\n----- {experiment_name} -----")

    X = df[columns].to_numpy(dtype=float)

    assert np.all(np.isfinite(X))

    print("Feature matrix:", X.shape)

    predictions = np.empty(
        len(y),
        dtype=object
    )

    assigned = np.zeros(
        len(y), dtype=bool
    )

    accuracies = []
    f1_scores = []
    selected_counts = []
    training_times = []
    prediction_times = []

    for fold in sorted(np.unique(fold_values)):

        train_idx = np.flatnonzero(
            fold_values != fold
        )

        test_idx = np.flatnonzero(
            fold_values == fold
        )

        assert not (
            set(groups[train_idx])
            & set(groups[test_idx])
        )

        assert len(np.unique(y[train_idx])) == 40
        assert len(np.unique(y[test_idx])) == 40

        model = clone(template)

        fit_start = time.perf_counter()

        model.fit(
            X[train_idx],
            y[train_idx]
        )

        training_time = (
            time.perf_counter() - fit_start
        )

        predict_start = time.perf_counter()

        predicted = model.predict(
            X[test_idx]
        )

        prediction_time = (
            time.perf_counter() - predict_start
        )

        predictions[test_idx] = predicted
        assigned[test_idx] = True

        accuracy = accuracy_score(
            y[test_idx],
            predicted
        )

        macro_f1 = f1_score(
            y[test_idx],
            predicted,
            labels=classes,
            average="macro",
            zero_division=0
        )

        selected = int(
            model.named_steps[
                "feature_selection"
            ].get_support().sum()
        )

        accuracies.append(accuracy)
        f1_scores.append(macro_f1)
        selected_counts.append(selected)
        training_times.append(training_time)

        prediction_ms = (
            prediction_time
            / len(test_idx)
            * 1000
        )

        prediction_times.append(prediction_ms)

        fold_results.append({
            "experiment": experiment_name,
            "fold": fold,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "selected_features": selected,
            "training_seconds": training_time,
            "prediction_ms_per_recording":
                prediction_ms
        })

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}, "
            f"Selected={selected}, "
            f"Training={training_time:.2f}s"
        )

    assert assigned.all()

    predictions = predictions.astype(str)

    pooled_accuracy = accuracy_score(
        y, predictions
    )

    pooled_f1 = f1_score(
        y,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    prediction_df = df[
        ["mbid", "raga_name", "artist", "fold"]
    ].copy()

    prediction_df["predicted_raga"] = predictions

    prediction_df["correct"] = (
        prediction_df["raga_name"]
        == prediction_df["predicted_raga"]
    )

    if experiment_name == "E5c_baseline":

        original = pd.read_csv(
            evaluation_dir
            / "phrase_v3"
            / "E5c_multiresolution_predictions.csv"
        )

        comparison = prediction_df.merge(
            original[["mbid", "predicted_raga"]],
            on="mbid",
            suffixes=("_new", "_original"),
            validate="one_to_one"
        )

        assert len(comparison) == 480

        mismatches = int(
            (
                comparison["predicted_raga_new"]
                != comparison["predicted_raga_original"]
            ).sum()
        )

        print("Baseline mismatches:", mismatches)

        if mismatches != 0:
            raise RuntimeError(
                "V3 baseline reproduction failed"
            )

    prediction_df.to_csv(
        output_dir
        / f"{experiment_name}_predictions.csv",
        index=False
    )

    report = classification_report(
        y,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        output_dir
        / f"{experiment_name}_classification_report.csv"
    )

    model_size_mb = None

    if experiment_name != "E5c_baseline":

        final_model = clone(template)

        final_model.fit(X, y)

        model_path = (
            models_dir
            / f"raga_rf_{experiment_name}.joblib"
        )

        joblib.dump(
            {
                "model": final_model,
                "feature_columns": columns,
                "classes": classes,
                "experiment": experiment_name,
                "feature_version": "continuous_v4",
                "histogram_bins": 120,
                "bigram_min_duration": 0.05,
                "trigram_thresholds_ms": [
                    ms for ms in (20, 50)
                    if any(
                        c.startswith(f"trigram_{ms}ms_")
                        for c in columns
                    )
                ],
                "continuous_config": {
                    "analysis_rate": 100,
                    "window_seconds": 0.5,
                    "hop_seconds": 0.25,
                    "smoothing_seconds": 0.05,
                    "prominence": 30.0,
                    "stable_velocity": 100.0,
                    "gap_factor": 1.5
                },
                "fold_checksum": checksum
            },
            model_path
        )

        model_size_mb = (
            model_path.stat().st_size
            / (1024 ** 2)
        )

    else:

        model_size_mb = (
            (
                models_dir
                / "raga_rf_E5c_multiresolution.joblib"
            ).stat().st_size
            / (1024 ** 2)
        )

    summary.append({
        "experiment": experiment_name,
        "input_features": len(columns),
        "mean_selected_features":
            np.mean(selected_counts),
        "mean_accuracy":
            np.mean(accuracies),
        "std_accuracy":
            np.std(accuracies),
        "mean_macro_f1":
            np.mean(f1_scores),
        "pooled_accuracy": pooled_accuracy,
        "pooled_macro_f1": pooled_f1,
        "correct_predictions":
            int((y == predictions).sum()),
        "mean_training_seconds":
            np.mean(training_times),
        "mean_prediction_ms":
            np.mean(prediction_times),
        "model_size_mb": model_size_mb
    })

    print(
        "Pooled accuracy:",
        round(pooled_accuracy * 100, 2),
        "%"
    )

    print(
        "Pooled macro F1:",
        round(pooled_f1, 6)
    )


results = pd.DataFrame(summary)

baseline_accuracy = results.loc[
    results["experiment"] == "E5c_baseline",
    "pooled_accuracy"
].iloc[0]

results["improvement_pp"] = (
    results["pooled_accuracy"]
    - baseline_accuracy
) * 100

results = results.sort_values(
    "pooled_accuracy",
    ascending=False
)

results.to_csv(
    output_dir / "continuous_model_comparison.csv",
    index=False
)

pd.DataFrame(fold_results).to_csv(
    output_dir / "fold_results.csv",
    index=False
)

print("\n----- Final Experiment Results -----")

print(
    results.round(6).to_string(index=False)
)

fig, ax = plt.subplots(figsize=(12, 6))

ax.barh(
    results["experiment"],
    results["pooled_accuracy"] * 100
)

ax.axvline(
    baseline_accuracy * 100,
    linestyle="--",
    label="V3 baseline"
)

ax.set_xlim(0, 100)
ax.set_xlabel("Pooled accuracy (%)")
ax.set_title("Continuous and Hybrid Raga Recognition")
ax.invert_yaxis()
ax.legend()

plt.tight_layout()

plt.savefig(
    output_dir / "continuous_model_comparison.png",
    dpi=200
)

plt.close(fig)

print(
    "\nTotal experiment time:",
    round(time.perf_counter() - start_time, 2)
)

print("Results saved:", output_dir)
