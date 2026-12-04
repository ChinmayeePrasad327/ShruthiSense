
import numpy as np
import pandas as pd

from tqdm import tqdm

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.raga_features import (
    extract_pitch_histogram
)


def build_feature_dataset(
    metadata: pd.DataFrame,
    bins: int = 120
):

    records = []
    failures = []

    for _, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc="Extracting raga features",
        unit="recording"
    ):

        try:

            pitch = load_pitch_file(
                row["pitch_path"]
            )

            tonic = load_tonic_file(
                row["tonic_fine_path"]
            )

            histogram = extract_pitch_histogram(
                pitch["frequencies"],
                tonic,
                bins=bins
            )

            if histogram.shape != (bins,):
                raise ValueError(
                    "Invalid feature shape"
                )

            if not np.all(np.isfinite(histogram)):
                raise ValueError(
                    "Invalid numerical features"
                )

            if np.any(histogram < 0):
                raise ValueError(
                    "Negative histogram values"
                )

            if not np.isclose(histogram.sum(), 1.0):
                raise ValueError(
                    "Histogram is not normalized"
                )

            record = {
                "mbid": row["mbid"],
                "raga_id": row["raga_id"],
                "raga_name": row["raga_name"],
                "artist": row["artist"],
                "concert": row["concert"],
                "recording": row["recording"],
                "tonic": tonic,
                "duration": pitch["duration"],
                "voiced_percentage": (
                    pitch["voiced_percentage"]
                )
            }

            for i, value in enumerate(histogram):

                record[f"pitch_bin_{i:03d}"] = (
                    float(value)
                )

            records.append(record)

        except Exception as error:

            failures.append({
                "mbid": row["mbid"],
                "recording": row["recording"],
                "error": str(error)
            })

    return (
        pd.DataFrame(records),
        pd.DataFrame(
            failures,
            columns=[
                "mbid",
                "recording",
                "error"
            ]
        )
    )
