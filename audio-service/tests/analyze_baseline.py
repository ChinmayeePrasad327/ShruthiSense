
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from app.ml.dataset_loader import PROJECT_ROOT


evaluation_dir = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
)

models_dir = PROJECT_ROOT / "models"


# Load out-of-fold predictions

rf = pd.read_csv(
    evaluation_dir
    / "random_forest_predictions.csv"
)

svm = pd.read_csv(
    evaluation_dir
    / "svm_predictions.csv"
)


# Validate prediction records

if rf["mbid"].duplicated().any():
    raise ValueError("Duplicate RF predictions")

if svm["mbid"].duplicated().any():
    raise ValueError("Duplicate SVM predictions")

if set(rf["mbid"]) != set(svm["mbid"]):
    raise ValueError("Prediction IDs do not match")


# Combine predictions by recording ID

comparison = rf.merge(
    svm[["mbid", "raga_name", "predicted_raga"]],
    on="mbid",
    suffixes=("_rf", "_svm"),
    validate="one_to_one"
)

if not (
    comparison["raga_name_rf"]
    == comparison["raga_name_svm"]
).all():
    raise ValueError("Ground truth mismatch")

comparison["raga_name"] = (
    comparison["raga_name_rf"]
)

comparison["rf_correct"] = (
    comparison["raga_name"]
    == comparison["predicted_raga_rf"]
)

comparison["svm_correct"] = (
    comparison["raga_name"]
    == comparison["predicted_raga_svm"]
)


# Model agreement analysis

both_correct = (
    comparison["rf_correct"]
    & comparison["svm_correct"]
)

both_wrong = (
    ~comparison["rf_correct"]
    & ~comparison["svm_correct"]
)

rf_only = (
    comparison["rf_correct"]
    & ~comparison["svm_correct"]
)

svm_only = (
    ~comparison["rf_correct"]
    & comparison["svm_correct"]
)


print("\n----- Model Agreement -----")

print("Both correct:", both_correct.sum())
print("Both wrong:", both_wrong.sum())
print("Only RF correct:", rf_only.sum())
print("Only SVM correct:", svm_only.sum())

print(
    "Prediction agreement:",
    round(
        (
            comparison["predicted_raga_rf"]
            == comparison["predicted_raga_svm"]
        ).mean() * 100,
        2
    ),
    "%"
)


# Per-raga performance

raga_performance = (
    comparison.groupby("raga_name")
    .agg(
        recordings=("mbid", "count"),
        rf_correct=("rf_correct", "sum"),
        svm_correct=("svm_correct", "sum"),
        rf_recall=("rf_correct", "mean"),
        svm_recall=("svm_correct", "mean")
    )
    .reset_index()
)

raga_performance = (
    raga_performance.sort_values(
        "rf_recall",
        ascending=False
    )
)

print("\n----- Best Performing Ragas -----")

print(
    raga_performance.head(10)
    .to_string(index=False)
)

print("\n----- Most Difficult Ragas -----")

print(
    raga_performance.tail(10)
    .sort_values("rf_recall")
    .to_string(index=False)
)


# Most frequent misclassifications

def get_confused_pairs(
    dataframe,
    prediction_column
):

    errors = dataframe[
        dataframe["raga_name"]
        != dataframe[prediction_column]
    ]

    return (
        errors.groupby([
            "raga_name",
            prediction_column
        ])
        .size()
        .reset_index(name="count")
        .sort_values(
            "count",
            ascending=False
        )
    )


rf_confusions = get_confused_pairs(
    comparison,
    "predicted_raga_rf"
)

svm_confusions = get_confused_pairs(
    comparison,
    "predicted_raga_svm"
)

print("\n----- Top RF Confusions -----")

print(
    rf_confusions.head(15)
    .to_string(index=False)
)

print("\n----- Top SVM Confusions -----")

print(
    svm_confusions.head(15)
    .to_string(index=False)
)


# Save error analysis

raga_performance.to_csv(
    evaluation_dir / "per_raga_comparison.csv",
    index=False
)

comparison[both_wrong].to_csv(
    evaluation_dir / "common_model_errors.csv",
    index=False
)

rf_confusions.to_csv(
    evaluation_dir / "rf_confused_pairs.csv",
    index=False
)

svm_confusions.to_csv(
    evaluation_dir / "svm_confused_pairs.csv",
    index=False
)

comparison.to_csv(
    evaluation_dir / "prediction_comparison.csv",
    index=False
)


# Visualize per-raga recall

plot_df = raga_performance.sort_values(
    "rf_recall"
)

positions = np.arange(len(plot_df))

fig, ax = plt.subplots(
    figsize=(13, 16)
)

ax.barh(
    positions - 0.18,
    plot_df["rf_recall"] * 100,
    height=0.35,
    label="Random Forest"
)

ax.barh(
    positions + 0.18,
    plot_df["svm_recall"] * 100,
    height=0.35,
    label="SVM"
)

ax.set_yticks(positions)

ax.set_yticklabels(
    plot_df["raga_name"]
)

ax.set_xlim(0, 105)

ax.set_xlabel("Recall (%)")

ax.set_title(
    "Per-Raga Classification Performance"
)

ax.legend()

ax.grid(axis="x", alpha=0.3)

plt.tight_layout()

plt.savefig(
    evaluation_dir / "per_raga_comparison.png",
    dpi=200
)

plt.close(fig)


# Random Forest feature importance

artifact = joblib.load(
    models_dir
    / "raga_random_forest_v1.joblib"
)

model = artifact["model"]

importances = model.feature_importances_

bins = artifact["bins"]

bin_width = 1200 / bins

cents = np.arange(bins) * bin_width

importance_df = pd.DataFrame({
    "pitch_bin": np.arange(bins),
    "relative_cents": cents,
    "importance": importances
})

importance_df = (
    importance_df.sort_values(
        "importance",
        ascending=False
    )
)

print("\n----- Top 15 Important Pitch Bins -----")

print(
    importance_df.head(15)
    .to_string(index=False)
)

importance_df.to_csv(
    evaluation_dir / "rf_feature_importance.csv",
    index=False
)


# Plot feature importance

fig, ax = plt.subplots(
    figsize=(14, 5)
)

ax.bar(
    cents,
    importances,
    width=bin_width * 0.9
)

ax.set_xticks(
    np.arange(0, 1200, 100)
)

ax.set_xticklabels([
    "S", "R1", "R2/G1", "R3/G2",
    "G3", "M1", "M2", "P",
    "D1", "D2/N1", "D3/N2", "N3"
])

ax.set_xlabel("Relative pitch position")

ax.set_ylabel("Feature importance")

ax.set_title(
    "Random Forest Pitch Feature Importance"
)

ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    evaluation_dir / "rf_feature_importance.png",
    dpi=200
)

plt.close(fig)

print("\n----- Error Analysis Completed -----")

print("Results saved in:", evaluation_dir)
