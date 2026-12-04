
import time
import numpy as np
import pandas as pd

from tqdm import tqdm

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.melodic_features import (
    extract_transition_features
)


PROCESSED_DIR = (
    PROJECT_ROOT / "datasets" / "processed"
)


def build_transition_dataset(
    min_duration: float = 0.05
):

    metadata = pd.read_csv(
        PROCESSED_DIR / "carnatic_metadata.csv"
    )

    baseline = pd.read_csv(
        PROCESSED_DIR / "raga_features_v1.csv"
    )

    if not metadata["mbid"].is_unique:
        raise ValueError("Duplicate metadata IDs")

    if not baseline["mbid"].is_unique:
        raise ValueError("Duplicate baseline IDs")

    if set(metadata["mbid"]) != set(baseline["mbid"]):
        raise ValueError("Recording ID mismatch")

    transition_columns = [
        f"transition_{i:02d}_{j:02d}"
        for i in range(12)
        for j in range(12)
    ]

    records = []
    diagnostics = []
    failures = []

    start_time = time.perf_counter()

    for row in tqdm(
        metadata.itertuples(index=False),
        total=len(metadata),
        desc="Extracting melodic transitions"
    ):

        try:

            pitch = load_pitch_file(
                row.pitch_path
            )

            tonic = load_tonic_file(
                row.tonic_fine_path
            )

            result = extract_transition_features(
                pitch["frequencies"],
                pitch["timestamps"],
                tonic,
                min_duration=min_duration
            )

            vector = result["feature_vector"]

            if vector.shape != (144,):
                raise ValueError(
                    "Unexpected feature dimensions"
                )

            if not np.all(np.isfinite(vector)):
                raise ValueError(
                    "Invalid numerical features"
                )

            if np.any(vector < 0):
                raise ValueError(
                    "Negative transition features"
                )

            if result["total_transitions"] > 0:

                if not np.isclose(vector.sum(), 1):
                    raise ValueError(
                        "Normalization failed"
                    )

            elif not np.isclose(vector.sum(), 0):

                raise ValueError(
                    "Invalid empty transition matrix"
                )

            record = {"mbid": row.mbid}

            record.update(
                dict(zip(
                    transition_columns,
                    vector
                ))
            )

            records.append(record)

            diagnostics.append({
                "mbid": row.mbid,
                "raga_name": row.raga_name,
                "accepted_segments":
                    result["accepted_segments"],
                "rejected_segments":
                    result["rejected_segments"],
                "total_transitions":
                    result["total_transitions"],
                "unique_transitions":
                    np.count_nonzero(
                        result["transition_matrix"]
                    )
            })

        except Exception as error:

            failures.append({
                "mbid": row.mbid,
                "raga_name": row.raga_name,
                "error": str(error)
            })

    elapsed = time.perf_counter() - start_time

    print("\n----- Transition Extraction Summary -----")

    print("Input recordings:", len(metadata))
    print("Successful:", len(records))
    print("Failed:", len(failures))
    print("Processing time:", round(elapsed, 2))

    if failures:

        pd.DataFrame(failures).to_csv(
            PROCESSED_DIR / "transition_failures.csv",
            index=False
        )

        raise RuntimeError(
            "Transition extraction incomplete. "
            "Check transition_failures.csv"
        )

    transitions = pd.DataFrame(records)

    combined = baseline.merge(
        transitions,
        on="mbid",
        how="left",
        validate="one_to_one"
    )

    if len(combined) != len(baseline):
        raise ValueError("Unexpected recording count")

    transition_matrix = combined[
        transition_columns
    ].to_numpy(dtype=float)

    if not np.all(np.isfinite(transition_matrix)):
        raise ValueError("Missing transition features")

    diagnostic_df = pd.DataFrame(diagnostics)

    zero_transitions = int(
        (diagnostic_df["total_transitions"] == 0)
        .sum()
    )

    print("\n----- Transition Dataset Statistics -----")

    print(
        "Transition matrix shape:",
        transition_matrix.shape
    )

    print(
        "Combined feature dimensions:",
        120 + len(transition_columns)
    )

    print(
        "Recordings with zero transitions:",
        zero_transitions
    )

    print(
        diagnostic_df[
            [
                "accepted_segments",
                "rejected_segments",
                "total_transitions",
                "unique_transitions"
            ]
        ].describe().to_string()
    )

    output_path = (
        PROCESSED_DIR / "raga_features_v2.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    diagnostic_df.to_csv(
        PROCESSED_DIR / "transition_diagnostics.csv",
        index=False
    )

    print("\nFeatures saved:", output_path)

    return combined
