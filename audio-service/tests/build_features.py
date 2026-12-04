
import time
import pandas as pd
import numpy as np

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.feature_builder import (
    build_feature_dataset
)


processed_dir = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

metadata_path = (
    processed_dir / "carnatic_metadata.csv"
)

metadata = pd.read_csv(metadata_path)

start_time = time.perf_counter()

features, failures = build_feature_dataset(
    metadata,
    bins=120
)

elapsed = time.perf_counter() - start_time


print("\n----- Feature Extraction Summary -----")

print("Input recordings:", len(metadata))

print("Successful recordings:", len(features))

print("Failed recordings:", len(failures))

print(
    "Processing time:",
    round(elapsed, 2),
    "seconds"
)

failures.to_csv(
    processed_dir / "feature_failures.csv",
    index=False
)

if not failures.empty:

    print("\n----- Failed Recordings -----")

    print(failures.to_string(index=False))

    raise RuntimeError(
        "Resolve feature extraction failures "
        "before training"
    )


feature_columns = [
    column for column in features.columns
    if column.startswith("pitch_bin_")
]

X = features[feature_columns].to_numpy()

y = features["raga_name"].to_numpy()


print("\n----- Training Data Summary -----")

print("Feature matrix shape:", X.shape)

print("Target vector shape:", y.shape)

print("Unique classes:", len(np.unique(y)))

print("NaN values:", np.isnan(X).sum())

print("Infinite values:", np.isinf(X).sum())

print(
    "All histograms normalized:",
    np.allclose(X.sum(axis=1), 1.0)
)

print("\n----- Class Distribution -----")

print(features["raga_name"].value_counts())

output_path = (
    processed_dir / "raga_features_v1.csv"
)

features.to_csv(
    output_path,
    index=False
)

print("\nFeatures saved:", output_path)

print(
    "Feature CSV size:",
    round(
        output_path.stat().st_size / 1024,
        2
    ),
    "KB"
)
