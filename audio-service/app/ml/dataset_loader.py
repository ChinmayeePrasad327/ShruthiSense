
import json
import pandas as pd

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "compmusic_raga"
    / "RagaDataset"
    / "Carnatic"
)


def load_dataset_metadata(
    dataset_root: Path = DATASET_ROOT
) -> pd.DataFrame:

    info_path = dataset_root / "_info_"

    metadata_path = (
        info_path / "path_mbid_ragaid.json"
    )

    raga_mapping_path = (
        info_path / "ragaId_to_ragaName_mapping.json"
    )

    with open(
        metadata_path, "r", encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    with open(
        raga_mapping_path, "r", encoding="utf-8"
    ) as file:
        raga_mapping = json.load(file)

    if not isinstance(raga_mapping, dict):
        raise ValueError("Unexpected raga mapping format")

    records = []

    for mbid, information in metadata.items():

        raga_id = information["ragaid"]

        original_path = Path(information["path"])

        parts = original_path.parts

        audio_index = parts.index("audio")

        relative_path = Path(
            *parts[audio_index + 1:]
        )

        # Convert audio path to feature path
        feature_path = (
            dataset_root
            / "features"
            / relative_path
        )

        relative_parts = relative_path.parts

        raga_name = raga_mapping.get(raga_id)

        if not isinstance(raga_name, str):
            raise ValueError(
                f"Unexpected mapping for {raga_id}: "
                f"{raga_name}"
            )

        record = {
            "mbid": mbid,
            "raga_id": raga_id,
            "raga_name": raga_name,
            "artist": relative_parts[1],
            "concert": relative_parts[2],
            "recording": relative_path.name,

            "pitch_path": str(feature_path) + ".pitch",

            "tonic_path": str(feature_path) + ".tonic",

            "tonic_fine_path": (
                str(feature_path) + ".tonicFine"
            ),

            "processed_pitch_path": (
                str(feature_path) + ".pitchSilIntrpPP"
            ),

            "nyas_path": (
                str(feature_path) + ".flatSegNyas"
            ),

            "tani_path": (
                str(feature_path) + ".taniSegKNN"
            )
        }

        records.append(record)

    return pd.DataFrame(records)
