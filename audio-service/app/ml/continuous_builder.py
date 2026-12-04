
import time
import numpy as np
import pandas as pd

from tqdm import tqdm

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.continuous_features import (
    extract_continuous_features,
    FEATURE_NAMES
)


PROCESSED_DIR = (
    PROJECT_ROOT / "datasets" / "processed"
)


def build_continuous_dataset():

    metadata = pd.read_csv(
        PROCESSED_DIR / "carnatic_metadata.csv"
    )

    baseline = pd.read_csv(
        PROCESSED_DIR / "raga_features_v3.csv"
    )

    assert metadata["mbid"].is_unique
    assert baseline["mbid"].is_unique

    assert set(metadata["mbid"]) == set(
        baseline["mbid"]
    )

    identity_columns = [
        "mbid", "artist", "raga_name"
    ]

    pd.testing.assert_frame_equal(
        metadata[identity_columns]
        .sort_values("mbid")
        .reset_index(drop=True),

        baseline[identity_columns]
        .sort_values("mbid")
        .reset_index(drop=True)
    )

    records = []
    diagnostics = []
    failures = []

    start_time = time.perf_counter()

    for row in tqdm(
        metadata.itertuples(index=False),
        total=len(metadata),
        desc="Extracting continuous descriptors"
    ):

        try:

            pitch = load_pitch_file(
                row.pitch_path
            )

            tonic = load_tonic_file(
                row.tonic_fine_path
            )

            result = extract_continuous_features(
                pitch["frequencies"],
                pitch["timestamps"],
                tonic,
                analysis_rate=100,
                window_seconds=0.5,
                hop_seconds=0.25,
                smoothing_seconds=0.05,
                prominence=30.0,
                stable_velocity=100.0
            )

            vector = result["feature_vector"]

            if vector.shape != (60,):
                raise ValueError(
                    "Unexpected feature dimensions"
                )

            if not np.all(np.isfinite(vector)):
                raise ValueError(
                    "Non-finite feature values"
                )

            if not result["has_valid_windows"]:
                raise ValueError(
                    "No valid continuous windows"
                )

            record = {"mbid": row.mbid}

            record.update(
                dict(zip(FEATURE_NAMES, vector))
            )

            records.append(record)

            diagnostics.append({
                "mbid": row.mbid,
                "raga_name": row.raga_name,
                "artist": row.artist,
                "duration_seconds": pitch["duration"],
                "total_windows":
                    result["total_windows"],
                "voiced_regions":
                    result["voiced_regions"],
                "resampled_frames":
                    result["resampled_frames"],
                "has_valid_windows":
                    result["has_valid_windows"],
                "windows_per_minute": (
                    result["total_windows"]
                    / (pitch["duration"] / 60)
                )
            })

        except Exception as error:

            failures.append({
                "mbid": row.mbid,
                "raga_name": row.raga_name,
                "error": str(error)
            })

    elapsed = time.perf_counter() - start_time

    print("\n----- Extraction Summary -----")

    print("Input recordings:", len(metadata))
    print("Successful:", len(records))
    print("Failed:", len(failures))
    print("Processing time:", round(elapsed, 2))

    failure_df = pd.DataFrame(
        failures,
        columns=["mbid", "raga_name", "error"]
    )

    failure_df.to_csv(
        PROCESSED_DIR / "continuous_failures.csv",
        index=False
    )

    diagnostic_df = pd.DataFrame(diagnostics)

    diagnostic_df.to_csv(
        PROCESSED_DIR / "continuous_diagnostics.csv",
        index=False
    )

    if failures:
        raise RuntimeError(
            "Continuous extraction incomplete. "
            "Check continuous_failures.csv"
        )

    continuous_df = pd.DataFrame(records)

    combined = baseline.merge(
        continuous_df,
        on="mbid",
        how="left",
        sort=False,
        validate="one_to_one"
    )

    assert len(combined) == 480

    assert combined["mbid"].equals(
        baseline["mbid"]
    )

    X = combined[
        FEATURE_NAMES
    ].to_numpy(dtype=float)

    assert X.shape == (480, 60)
    assert np.all(np.isfinite(X))

    print("\n----- Continuous Feature Statistics -----")

    print("Feature matrix:", X.shape)

    print(
        "Total valid windows:",
        diagnostic_df["total_windows"].sum()
    )

    print(
        "Zero-window recordings:",
        (diagnostic_df["total_windows"] == 0).sum()
    )

    print(
        diagnostic_df[
            [
                "total_windows",
                "voiced_regions",
                "resampled_frames",
                "windows_per_minute"
            ]
        ].describe().round(3).to_string()
    )

    print("\n----- Descriptor Statistics -----")

    mean_columns = [
        c for c in FEATURE_NAMES
        if c.endswith("_mean")
    ]

    print(
        combined[mean_columns]
        .describe()
        .T
        .round(4)
        .to_string()
    )

    output_path = (
        PROCESSED_DIR / "raga_features_v4.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    print("\nTotal model feature dimensions:", 3780)
    print("Saved:", output_path)

    return combined
