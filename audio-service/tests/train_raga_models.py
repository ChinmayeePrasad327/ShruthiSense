
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay
)

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.raga_trainer import (
    create_models,
    create_validated_splits,
    evaluate_model
)


feature_path = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "raga_features_v1.csv"
)

df = pd.read_csv(feature_path)

feature_columns = sorted([
    column for column in df.columns
    if column.startswith("pitch_bin_")
])

X = df[feature_columns].to_numpy()

y = df["raga_name"].to_numpy()

groups = df["artist"].to_numpy()

if X.shape[1] != 120:
    raise ValueError("Expected 120 features")

if not np.all(np.isfinite(X)):
    raise ValueError("Invalid training features")


print("\n----- Training Dataset -----")

print("X shape:", X.shape)

print("Classes:", len(np.unique(y)))

print("Artists:", len(np.unique(groups)))


print("\n----- Artist Coverage -----")

artist_coverage = (
    df.groupby("raga_name")["artist"]
    .nunique()
)

print(artist_coverage.to_string())

print(
    "\nMinimum artists per raga:",
    artist_coverage.min()
)


splits = create_validated_splits(
    X, y, groups
)

print("\nValidated folds:", len(splits))


models_dir = PROJECT_ROOT / "models"

evaluation_dir = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
)

models_dir.mkdir(
    parents=True,
    exist_ok=True
)

evaluation_dir.mkdir(
    parents=True,
    exist_ok=True
)


models = create_models()

summary = []

classes = sorted(np.unique(y))


for name, model in models.items():

    print(f"\n----- Training {name} -----")

    result = evaluate_model(
        model,
        X,
        y,
        groups,
        splits
    )

    predictions = result.pop("predictions")

    print(
        "Mean accuracy:",
        round(result["mean_accuracy"] * 100, 2),
        "%"
    )

    print(
        "Pooled accuracy:",
        round(result["pooled_accuracy"] * 100, 2),
        "%"
    )

    print(
        "Mean macro F1:",
        round(result["mean_macro_f1"], 4)
    )

    print(
        "Accuracy standard deviation:",
        round(result["std_accuracy"], 4)
    )


    report = classification_report(
        y,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        evaluation_dir
        / f"{name}_classification_report.csv"
    )

    with open(
        evaluation_dir
        / f"{name}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )


    # Save out-of-fold predictions

    prediction_df = df[
        ["mbid", "artist", "raga_name"]
    ].copy()

    prediction_df["predicted_raga"] = (
        predictions
    )

    prediction_df.to_csv(
        evaluation_dir
        / f"{name}_predictions.csv",
        index=False
    )


    # Generate confusion matrix

    fig, ax = plt.subplots(
        figsize=(18, 16)
    )

    ConfusionMatrixDisplay.from_predictions(
        y,
        predictions,
        labels=classes,
        xticks_rotation=90,
        cmap="Blues",
        include_values=False,
        ax=ax
    )

    ax.set_title(
        f"{name} - Out-of-Fold Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        evaluation_dir
        / f"{name}_confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)


    # Fit final deployment model
    # using all available recordings

    final_model = clone(model)

    final_model.fit(X, y)

    artifact = {
        "model": final_model,
        "model_name": name,
        "feature_columns": feature_columns,
        "feature_version": "pitch_histogram_v1",
        "bins": 120,
        "classes": classes
    }

    model_path = (
        models_dir
        / f"raga_{name}_v1.joblib"
    )

    joblib.dump(
        artifact,
        model_path
    )

    print("Model saved:", model_path)

    summary.append({
        "model": name,
        "mean_accuracy": result["mean_accuracy"],
        "std_accuracy": result["std_accuracy"],
        "mean_macro_f1": result["mean_macro_f1"],
        "pooled_accuracy": result["pooled_accuracy"],
        "pooled_macro_f1": result["pooled_macro_f1"]
    })


summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    evaluation_dir
    / "baseline_model_comparison.csv",
    index=False
)

print("\n----- Final Model Comparison -----")

print(
    summary_df.to_string(index=False)
)
