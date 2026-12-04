
import hashlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from app.ml.dataset_loader import PROJECT_ROOT


processed_dir = (
    PROJECT_ROOT / "datasets" / "processed"
)

models_dir = PROJECT_ROOT / "models"

evaluation_dir = (
    PROJECT_ROOT / "research" / "evaluation"
)

output_dir = evaluation_dir / "ablation_v2"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# Load combined dataset

df = pd.read_csv(
    processed_dir / "raga_features_v2.csv"
)

fold_path = (
    processed_dir
    / "baseline_fold_assignments.csv"
)

expected_checksum = (
    "0cf6326f6f1a7f380db81efc18a960f33196"
    "c6587dbbc956490581404461c9f1"
)

actual_checksum = hashlib.sha256(
    fold_path.read_bytes()
).hexdigest()

if actual_checksum != expected_checksum:
    raise ValueError("Fold manifest has changed")

folds = pd.read_csv(fold_path)

if set(df["mbid"]) != set(folds["mbid"]):
    raise ValueError("Fold recording IDs mismatch")

df = df.merge(
    folds[["mbid", "artist", "raga_name", "fold"]],
    on=["mbid", "artist", "raga_name"],
    how="inner",
    validate="one_to_one"
)

assert len(df) == 480
assert df["mbid"].is_unique

assert (
    df.groupby("artist")["fold"]
    .nunique()
    .max() == 1
)


# Identify feature columns

histogram_columns = sorted([
    column
    for column in df.columns
    if column.startswith("pitch_bin_")
])

transition_columns = sorted([
    column
    for column in df.columns
    if column.startswith("transition_")
])

assert len(histogram_columns) == 120
assert len(transition_columns) == 144


experiments = {
    "E1_histogram": histogram_columns,
    "E2_transitions": transition_columns,
    "E3_combined": (
        histogram_columns
        + transition_columns
    )
}


# Load original model configurations

model_templates = {}

for model_name in [
    "random_forest",
    "svm"
]:

    artifact = joblib.load(
        models_dir
        / f"raga_{model_name}_v1.joblib"
    )

    model_templates[model_name] = (
        artifact["model"]
    )


y = df["raga_name"].to_numpy()

groups = df["artist"].to_numpy()

fold_values = df["fold"].to_numpy()

classes = np.unique(y)

assert len(classes) == 40

results = []


def evaluate_experiment(
    experiment_name,
    feature_columns,
    model_name,
    template
):

    X = df[
        feature_columns
    ].to_numpy(dtype=float)

    if not np.all(np.isfinite(X)):
        raise ValueError("Invalid features")

    predictions = np.empty(
        len(y),
        dtype=object
    )

    assigned = np.zeros(
        len(y),
        dtype=bool
    )

    fold_accuracies = []
    fold_f1_scores = []

    print(
        f"\n----- {experiment_name} | "
        f"{model_name} -----"
    )

    print("Feature matrix:", X.shape)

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

        model.fit(
            X[train_idx],
            y[train_idx]
        )

        predicted = model.predict(
            X[test_idx]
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

        fold_accuracies.append(accuracy)

        fold_f1_scores.append(macro_f1)

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

    assert assigned.all()

    predictions = predictions.astype(str)

    pooled_accuracy = accuracy_score(
        y,
        predictions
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

    prediction_df.to_csv(
        output_dir
        / f"{experiment_name}_{model_name}_predictions.csv",
        index=False
    )

    # Verify reconstructed baseline predictions

    if experiment_name == "E1_histogram":

        original = pd.read_csv(
            evaluation_dir
            / f"{model_name}_predictions.csv"
        )

        comparison = prediction_df.merge(
            original[["mbid", "predicted_raga"]],
            on="mbid",
            suffixes=("_new", "_original"),
            validate="one_to_one"
        )

        assert len(comparison) == len(df)

        mismatches = int(
            (
                comparison["predicted_raga_new"]
                != comparison["predicted_raga_original"]
            ).sum()
        )

        print("Baseline prediction mismatches:", mismatches)

        if mismatches != 0:

            raise RuntimeError(
                "Original baseline not reproduced. "
                "Check feature ordering, model seed "
                "and evaluation partitions."
            )

    print(
        "Pooled accuracy:",
        round(pooled_accuracy * 100, 2),
        "%"
    )

    print(
        "Pooled macro F1:",
        round(pooled_f1, 4)
    )

    # Save final model trained on all recordings

    final_model = clone(template)

    final_model.fit(X, y)

    joblib.dump(
        {
            "model": final_model,
            "feature_columns": feature_columns,
            "experiment": experiment_name,
            "classes": classes,
            "bins": 120,
            "min_duration": 0.05,
            "fold_checksum": actual_checksum
        },
        models_dir
        / f"raga_{model_name}_{experiment_name}.joblib"
    )

    return {
        "experiment": experiment_name,
        "model": model_name,
        "features": len(feature_columns),
        "mean_accuracy": np.mean(fold_accuracies),
        "std_accuracy": np.std(fold_accuracies),
        "mean_macro_f1": np.mean(fold_f1_scores),
        "pooled_accuracy": pooled_accuracy,
        "pooled_macro_f1": pooled_f1,
        "correct_predictions": int(
            (y == predictions).sum()
        )
    }


# Run all six model configurations

for experiment_name, columns in experiments.items():

    for model_name, template in model_templates.items():

        result = evaluate_experiment(
            experiment_name,
            columns,
            model_name,
            template
        )

        results.append(result)


# Save comparative results

summary = pd.DataFrame(results)

print("\n----- Ablation Study Results -----")

print(summary.to_string(index=False))

summary.to_csv(
    output_dir / "ablation_results.csv",
    index=False
)


# Compare accuracy improvements

for model_name in model_templates:

    model_results = summary[
        summary["model"] == model_name
    ].set_index("experiment")

    baseline = model_results.loc[
        "E1_histogram",
        "pooled_accuracy"
    ]

    combined = model_results.loc[
        "E3_combined",
        "pooled_accuracy"
    ]

    improvement = (
        combined - baseline
    ) * 100

    print(
        f"{model_name}: "
        f"Feature fusion improvement = "
        f"{improvement:+.2f} percentage points"
    )


# Generate comparative accuracy chart

plot_df = summary.pivot(
    index="experiment",
    columns="model",
    values="pooled_accuracy"
) * 100

ax = plot_df.plot(
    kind="bar",
    figsize=(11, 6),
    rot=0
)

ax.set_ylim(0, 105)

ax.set_ylabel("Pooled accuracy (%)")

ax.set_title(
    "Raga Recognition - Feature Ablation Study"
)

ax.axhline(
    2.5,
    linestyle="--",
    label="Random guessing"
)

ax.legend()

plt.tight_layout()

plt.savefig(
    output_dir / "ablation_accuracy.png",
    dpi=200
)

plt.close()

print("\nResults saved in:", output_dir)
