
import numpy as np
import pandas as pd

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.phrase_features import (
    extract_phrase_features
)


metadata = pd.read_csv(
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "carnatic_metadata.csv"
)

selected_ragas = [
    "Mōhanaṁ",
    "Madhyamāvati",
    "Śrī",
    "Kānaḍa",
    "Yadukula kāṁbōji"
]

for raga in selected_ragas:

    rows = metadata[
        metadata["raga_name"] == raga
    ]

    if rows.empty:

        print("Raga not found:", raga)

        continue

    row = rows.iloc[0]

    pitch = load_pitch_file(
        row["pitch_path"]
    )

    tonic = load_tonic_file(
        row["tonic_fine_path"]
    )

    result = extract_phrase_features(
        pitch["frequencies"],
        pitch["timestamps"],
        tonic,
        n=3
    )

    print("\n" + "=" * 50)

    print("Raga:", row["raga_name"])
    print("Recording:", row["recording"])
    print("Artist:", row["artist"])

    print("Total phrases:", result["total_phrases"])

    print("Unique phrases:", result["unique_phrases"])

    print(
        "Contiguous sequences:",
        result["sequence_count"]
    )

    print(
        "Longest sequence:",
        result["longest_sequence"]
    )

    vector = result["feature_vector"]

    print("Feature shape:", vector.shape)

    print("Feature sum:", vector.sum())

    sparsity = (
        1 - np.count_nonzero(vector) / len(vector)
    ) * 100

    print("Sparsity:", round(sparsity, 2), "%")

    print("\nTop 10 pitch-class phrases:")

    for phrase in result["top_phrases"][:10]:

        print(
            phrase["phrase"],
            "| Count:",
            phrase["count"]
        )
