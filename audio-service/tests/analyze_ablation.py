
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from app.ml.dataset_loader import PROJECT_ROOT


evaluation_dir = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "ablation_v2"
)

baseline = pd.read_csv(
    evaluation_dir
    / "E1_histogram_random_forest_predictions.csv"
)

combined = pd.read_csv(
    evaluation_dir
    / "E3_combined_random_forest_predictions.csv"
)

assert set(baseline["mbid"]) == set(combined["mbid"])

df = baseline.merge(
    combined[
        ["mbid", "raga_name", "fold", "predicted_raga"]
    ],
    on=["mbid", "raga_name", "fold"],
    suffixes=("_baseline", "_combined"),
    validate="one_to_one"
)

assert len(df) == 480

df["baseline_correct"] = (
    df["raga_name"]
    == df["predicted_raga_baseline"]
)

df["combined_correct"] = (
    df["raga_name"]
    == df["predicted_raga_combined"]
)

improved = (
    ~df["baseline_correct"]
    & df["combined_correct"]
)

regressed = (
    df["baseline_correct"]
    & ~df["combined_correct"]
)

both_correct = (
    df["baseline_correct"]
    & df["combined_correct"]
)

both_wrong = (
    ~df["baseline_correct"]
    & ~df["combined_correct"]
)

print("\n----- Prediction Changes -----")

print("Both correct:", both_correct.sum())
print("Both wrong:", both_wrong.sum())
print("Previously wrong, now correct:", improved.sum())
print("Previously correct, now wrong:", regressed.sum())

print(
    "Net improvement:",
    improved.sum() - regressed.sum()
)

# Per-raga performance

performance = (
    df.groupby("raga_name")
    .agg(
        recordings=("mbid", "count"),
        baseline_correct=("baseline_correct", "sum"),
        combined_correct=("combined_correct", "sum"),
        baseline_recall=("baseline_correct", "mean"),
        combined_recall=("combined_correct", "mean")
    )
    .reset_index()
)

performance["improvement_pp"] = (
    performance["combined_recall"]
    - performance["baseline_recall"]
) * 100

performance = performance.sort_values(
    "improvement_pp",
    ascending=False
)

print("\n----- Most Improved Ragas -----")

print(
    performance.head(10)
    .to_string(index=False)
)

print("\n----- Regressed Ragas -----")

print(
    performance[
        performance["improvement_pp"] < 0
    ].to_string(index=False)
)

print("\n----- Remaining Difficult Ragas -----")

print(
    performance.sort_values("combined_recall")
    .head(10)
    .to_string(index=False)
)

# Remaining confusion pairs

errors = df[~df["combined_correct"]]

confusions = (
    errors.groupby([
        "raga_name",
        "predicted_raga_combined"
    ])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print("\n----- Remaining Confusion Pairs -----")

print(confusions.head(15).to_string(index=False))

# Save analysis

performance.to_csv(
    evaluation_dir / "per_raga_improvement.csv",
    index=False
)

df[improved].to_csv(
    evaluation_dir / "corrected_predictions.csv",
    index=False
)

df[regressed].to_csv(
    evaluation_dir / "regressed_predictions.csv",
    index=False
)

confusions.to_csv(
    evaluation_dir / "combined_confusions.csv",
    index=False
)

# Visualization

plot_df = performance.sort_values("improvement_pp")

fig, ax = plt.subplots(figsize=(12, 15))

colors = np.where(
    plot_df["improvement_pp"] >= 0,
    "seagreen",
    "indianred"
)

ax.barh(
    plot_df["raga_name"],
    plot_df["improvement_pp"],
    color=colors
)

ax.axvline(0, color="black", linewidth=1)

ax.set_xlabel("Recall change (percentage points)")
ax.set_title("Effect of Melodic Transition Features")

ax.grid(axis="x", alpha=0.3)

plt.tight_layout()

plt.savefig(
    evaluation_dir / "per_raga_improvement.png",
    dpi=200
)

plt.close(fig)

print("\nAnalysis saved:", evaluation_dir)
