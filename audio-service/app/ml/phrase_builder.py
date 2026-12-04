
import time
import numpy as np
import pandas as pd

from tqdm import tqdm

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.phrase_features import (
    extract_phrase_features
)


PROCESSED_DIR = (
    PROJECT_ROOT / "datasets" / "processed"
)

THRESHOLDS_MS = (20, 50)
N_GRAMS = 3
DIMENSIONS = 12 ** N_GRAMS


def build_phrase_dataset():

    metadata = pd.read_csv(
        PROCESSED_DIR / "carnatic_metadata.csv"
    )

    baseline = pd.read_csv(
        PROCESSED_DIR / "raga_features_v2.csv"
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

    feature_columns = [
        f"trigram_{ms}ms_{i:04d}"
        for ms in THRESHOLDS_MS
        for i in range(DIMENSIONS)
    ]

    records = []
    diagnostics = []
    failures = []

    start_time = time.perf_counter()

    for row in tqdm(
        metadata.itertuples(index=False),
        total=len(metadata),
        desc="Extracting multi-resolution trigrams"
    ):

        try:

            pitch = load_pitch_file(
                row.pitch_path
            )

            tonic = load_tonic_file(
                row.tonic_fine_path
            )

            vectors = []
            recording_diagnostics = []

            for ms in THRESHOLDS_MS:

                result = extract_phrase_features(
                    pitch["frequencies"],
                    pitch["timestamps"],
                    tonic,
                    n=N_GRAMS,
                    min_duration=ms / 1000
                )

                vector = result["feature_vector"]

                if vector.shape != (DIMENSIONS,):
                    raise ValueError(
                        "Invalid trigram dimensions"
                    )

                if not np.all(np.isfinite(vector)):
                    raise ValueError(
                        "Non-finite features"
                    )

                if np.any(vector < 0):
                    raise ValueError(
                        "Negative feature values"
                    )

                total = result["total_phrases"]

                expected_sum = 1.0 if total > 0 else 0.0

                if not np.isclose(
                    vector.sum(),
                    expected_sum
                ):
                    raise ValueError(
                        "Normalization failure"
                    )

                vectors.append(vector)

                aba_count = sum(
                    count
                    for phrase, count
                    in result["counts"].items()
                    if phrase[0] == phrase[2]
                    and phrase[0] != phrase[1]
                )

                recording_diagnostics.append({
                    "mbid": row.mbid,
                    "raga_name": row.raga_name,
                    "threshold_ms": ms,
                    "total_trigrams": total,
                    "unique_trigrams":
                        result["unique_phrases"],
                    "sequence_count":
                        result["sequence_count"],
                    "longest_sequence":
                        result["longest_sequence"],
                    "sparsity_percentage": (
                        1 - np.count_nonzero(vector)
                        / DIMENSIONS
                    ) * 100,
                    "aba_ratio": (
                        aba_count / total
                        if total > 0 else 0.0
                    )
                })

            combined_vector = np.concatenate(
                vectors
            )

            record = {"mbid": row.mbid}

            record.update(
                dict(zip(
                    feature_columns,
                    combined_vector
                ))
            )

            records.append(record)

            diagnostics.extend(
                recording_diagnostics
            )

        except Exception as error:

            failures.append({
                "mbid": row.mbid,
                "raga_name": row.raga_name,
                "error": str(error)
            })

    print("\n----- Extraction Summary -----")

    print("Input recordings:", len(metadata))
    print("Successful:", len(records))
    print("Failed:", len(failures))

    print(
        "Processing time:",
        round(time.perf_counter() - start_time, 2)
    )

    failure_df = pd.DataFrame(
        failures,
        columns=["mbid", "raga_name", "error"]
    )

    failure_df.to_csv(
        PROCESSED_DIR / "phrase_failures.csv",
        index=False
    )

    if failures:
        raise RuntimeError(
            "Incomplete phrase extraction. "
            "Check phrase_failures.csv"
        )

    phrase_df = pd.DataFrame(records)

    combined = baseline.merge(
        phrase_df,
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
        feature_columns
    ].to_numpy(dtype=float)

    assert X.shape == (480, 3456)
    assert np.all(np.isfinite(X))

    diagnostic_df = pd.DataFrame(diagnostics)

    assert len(diagnostic_df) == 960

    print("\n----- Phrase Feature Statistics -----")

    for ms in THRESHOLDS_MS:

        group = diagnostic_df[
            diagnostic_df["threshold_ms"] == ms
        ]

        print(f"\nResolution: {ms} ms")

        print(
            "Zero-trigram recordings:",
            (group["total_trigrams"] == 0).sum()
        )

        print(
            group[
                [
                    "total_trigrams",
                    "unique_trigrams",
                    "longest_sequence",
                    "sparsity_percentage",
                    "aba_ratio"
                ]
            ].describe().round(3).to_string()
        )

    combined.to_csv(
        PROCESSED_DIR / "raga_features_v3.csv",
        index=False
    )

    diagnostic_df.to_csv(
        PROCESSED_DIR / "phrase_diagnostics.csv",
        index=False
    )

    print("\nNew trigram features:", X.shape)

    print(
        "Total model feature dimensions:",
        264 + X.shape[1]
    )

    print(
        "Saved:",
        PROCESSED_DIR / "raga_features_v3.csv"
    )

    return combined
