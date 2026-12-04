
import time
import numpy as np
import pandas as pd

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.continuous_features import (
    extract_continuous_features,
    FEATURE_NAMES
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

records = []

start_time = time.perf_counter()

for raga in selected_ragas:

    rows = metadata[
        metadata["raga_name"] == raga
    ]

    if rows.empty:
        raise ValueError(f"Missing raga: {raga}")

    row = rows.iloc[0]

    pitch = load_pitch_file(
        row["pitch_path"]
    )

    tonic = load_tonic_file(
        row["tonic_fine_path"]
    )

    result = extract_continuous_features(
        pitch["frequencies"],
        pitch["timestamps"],
        tonic
    )

    vector = result["feature_vector"]

    assert vector.shape == (60,)

    assert np.all(np.isfinite(vector))

    features = dict(zip(
        FEATURE_NAMES,
        vector
    ))

    print("\n" + "=" * 50)

    print("Raga:", raga)
    print("Recording:", row["recording"])
    print("Artist:", row["artist"])

    print(
        "Voiced regions:",
        result["voiced_regions"]
    )

    print(
        "Valid windows:",
        result["total_windows"]
    )

    print(
        "Feature shape:",
        vector.shape
    )

    print(
        "Valid representation:",
        result["has_valid_windows"]
    )

    print("\nMean continuous descriptors:")

    for name, value in features.items():

        if name.endswith("_mean"):

            print(
                f"{name:45s}: {value:.4f}"
            )

    records.append({
        "mbid": row["mbid"],
        "raga_name": raga,
        "recording": row["recording"],
        "total_windows": result["total_windows"],
        "has_valid_windows":
            result["has_valid_windows"],
        **features
    })


output_dir = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "continuous"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

pd.DataFrame(records).to_csv(
    output_dir / "sample_continuous_features.csv",
    index=False
)

print(
    "\nProcessing time:",
    round(time.perf_counter() - start_time, 2)
)

print("Results saved:", output_dir)

