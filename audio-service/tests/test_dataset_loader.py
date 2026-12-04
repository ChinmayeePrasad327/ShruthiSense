
from pathlib import Path

import matplotlib.pyplot as plt

from app.ml.dataset_loader import (
    load_dataset_metadata,
    PROJECT_ROOT
)


df = load_dataset_metadata()


print("\n----- Dataset Summary -----")

print("Total recordings:", len(df))

print("Unique recording IDs:", df["mbid"].nunique())

print("Unique ragas:", df["raga_id"].nunique())

print("Unique artists:", df["artist"].nunique())

print(
    "Unique artist-concert pairs:",
    df[["artist", "concert"]]
    .drop_duplicates()
    .shape[0]
)

print(
    "Duplicate recording IDs:",
    df["mbid"].duplicated().sum()
)


print("\n----- Sample Recordings -----")

print(
    df[
        [
            "raga_name",
            "artist",
            "recording"
        ]
    ].head(10).to_string(index=False)
)


print("\n----- Raga Distribution -----")

raga_counts = df["raga_name"].value_counts()

print(raga_counts.to_string())

print("\nMinimum recordings per raga:", raga_counts.min())

print("Maximum recordings per raga:", raga_counts.max())


print("\n----- Missing Metadata -----")

print(df.isna().sum())


print("\n----- Feature File Validation -----")

path_columns = [
    "pitch_path",
    "tonic_path",
    "tonic_fine_path",
    "processed_pitch_path",
    "nyas_path",
    "tani_path"
]

missing_total = 0

for column in path_columns:

    missing = df[column].apply(
        lambda path: not Path(path).is_file()
    )

    count = int(missing.sum())

    missing_total += count

    print(f"{column}: {count} missing")

    if count:
        print(df.loc[missing, column].head(3))


if missing_total:
    raise ValueError("Dataset contains missing feature files")


if df["mbid"].duplicated().any():
    raise ValueError("Duplicate recording identifiers")


print("\n----- Sample Pitch File -----")

pitch_path = Path(df.iloc[0]["pitch_path"])

with open(
    pitch_path, "r", encoding="utf-8"
) as file:

    for _ in range(10):

        line = file.readline()

        if not line:
            break

        print(line.strip())


print("\n----- Sample Tonic File -----")

tonic_path = Path(df.iloc[0]["tonic_fine_path"])

print(
    tonic_path.read_text(
        encoding="utf-8"
    )[:500]
)


print("\n----- Saving Processed Metadata -----")

output_dir = (
    PROJECT_ROOT / "datasets" / "processed"
)

output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "carnatic_metadata.csv"

df.to_csv(output_path, index=False)

print("Saved:", output_path)


# Visualize class distribution

plt.figure(figsize=(12, 10))

raga_counts.sort_values().plot(kind="barh")

plt.title("Carnatic Dataset - Raga Distribution")

plt.xlabel("Number of Recordings")

plt.ylabel("Raga")

plt.tight_layout()

plt.savefig(
    output_dir / "raga_distribution.png",
    dpi=200
)

plt.show()
