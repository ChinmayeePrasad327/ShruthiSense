
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.melodic_features import (
    extract_transition_features,
    PITCH_CLASSES
)

from app.ml.raga_features import (
    extract_pitch_histogram
)


processed_dir = (
    PROJECT_ROOT / "datasets" / "processed"
)

metadata = pd.read_csv(
    processed_dir / "carnatic_metadata.csv"
)

row = metadata.iloc[0]

pitch = load_pitch_file(
    row["pitch_path"]
)

tonic = load_tonic_file(
    row["tonic_fine_path"]
)

result = extract_transition_features(
    pitch["frequencies"],
    pitch["timestamps"],
    tonic
)

histogram = extract_pitch_histogram(
    pitch["frequencies"],
    tonic
)

combined = np.concatenate([
    histogram,
    result["feature_vector"]
])


print("\n----- Recording Information -----")

print("Recording:", row["recording"])
print("Artist:", row["artist"])
print("Raga:", row["raga_name"])
print("Tonic:", tonic)


print("\n----- Melodic Feature Statistics -----")

print(
    "Accepted segments:",
    result["accepted_segments"]
)

print(
    "Rejected short segments:",
    result["rejected_segments"]
)

print(
    "Total transitions:",
    result["total_transitions"]
)

print(
    "Unique transition types:",
    np.count_nonzero(
        result["transition_matrix"]
    )
)

print(
    "Transition feature shape:",
    result["feature_vector"].shape
)

print(
    "Normalized matrix sum:",
    result["normalized_matrix"].sum()
)

print(
    "Combined feature shape:",
    combined.shape
)


# Identify frequent melodic transitions

matrix = result["transition_matrix"]

pairs = []

for i in range(12):

    for j in range(12):

        if matrix[i, j] > 0:

            pairs.append({
                "source": PITCH_CLASSES[i],
                "destination": PITCH_CLASSES[j],
                "count": int(matrix[i, j])
            })

pairs_df = pd.DataFrame(
    pairs,
    columns=[
        "source",
        "destination",
        "count"
    ]
)

pairs_df = pairs_df.sort_values(
    "count",
    ascending=False
)

print("\n----- Top 15 Melodic Transitions -----")

print(
    pairs_df.head(15)
    .to_string(index=False)
)


# Visualize the transition matrix

fig, ax = plt.subplots(
    figsize=(10, 9)
)

image = ax.imshow(
    result["normalized_matrix"],
    cmap="Blues"
)

ax.set_xticks(range(12))
ax.set_yticks(range(12))

ax.set_xticklabels(
    PITCH_CLASSES,
    rotation=45
)

ax.set_yticklabels(
    PITCH_CLASSES
)

ax.set_xlabel("Destination pitch class")
ax.set_ylabel("Source pitch class")

ax.set_title(
    f"Melodic Transitions - {row['raga_name']}"
)

fig.colorbar(
    image,
    ax=ax,
    label="Relative transition frequency"
)

plt.tight_layout()

output_path = (
    processed_dir
    / "sample_transition_matrix.png"
)

plt.savefig(
    output_path,
    dpi=200
)

plt.close(fig)

print("\nVisualization saved:", output_path)
