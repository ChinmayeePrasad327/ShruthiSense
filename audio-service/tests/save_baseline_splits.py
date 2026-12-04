
import hashlib
import numpy as np
import pandas as pd

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.raga_trainer import (
    create_validated_splits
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

splits = create_validated_splits(
    X, y, groups
)

assert len(splits) == 4

fold_assignments = np.full(
    len(df),
    -1,
    dtype=int
)

print("\n----- Baseline Fold Assignments -----")

for fold, (train_idx, test_idx) in enumerate(
    splits,
    start=1
):

    assert np.all(
        fold_assignments[test_idx] == -1
    )

    fold_assignments[test_idx] = fold

    assert not (
        set(groups[train_idx])
        & set(groups[test_idx])
    )

    assert len(set(y[test_idx])) == 40
    assert len(set(y[train_idx])) == 40

    print(
        f"Fold {fold}: "
        f"Train={len(train_idx)}, "
        f"Test={len(test_idx)}, "
        f"Test artists={len(set(groups[test_idx]))}"
    )


assert np.all(fold_assignments > 0)

assignments = df[
    ["mbid", "artist", "raga_name"]
].copy()

assignments["fold"] = fold_assignments

assert assignments["mbid"].is_unique

assert (
    assignments.groupby("artist")["fold"]
    .nunique()
    .max()
    == 1
)

output_path = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "baseline_fold_assignments.csv"
)

if output_path.exists():

    existing = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(
        existing.sort_values("mbid").reset_index(drop=True),
        assignments.sort_values("mbid").reset_index(drop=True)
    )

else:

    assignments.to_csv(
        output_path,
        index=False
    )

checksum = hashlib.sha256(
    output_path.read_bytes()
).hexdigest()

print("\nAll fold validations PASSED")

print("Saved:", output_path)

print("SHA256:", checksum)
