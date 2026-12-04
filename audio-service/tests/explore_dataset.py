
import json

from pathlib import Path
from collections import Counter
from pprint import pprint


project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root
    / "datasets"
    / "raw"
    / "compmusic_raga"
    / "RagaDataset"
    / "Carnatic"
)

info_path = dataset_path / "_info_"
features_path = dataset_path / "features"

if not dataset_path.is_dir():
    raise FileNotFoundError("Extract the dataset first")

print("\n----- Metadata Files -----")

for file in info_path.iterdir():
    print(file.name)

print("\n----- Feature File Types -----")

feature_files = [
    file for file in features_path.rglob("*")
    if file.is_file()
]

extensions = Counter(
    file.suffix for file in feature_files
)

for extension, count in extensions.most_common():
    print(extension, ":", count)

print("\nTotal feature files:", len(feature_files))

print("\n----- Sample Feature Files -----")

for file in feature_files[:20]:
    print(file.relative_to(features_path))

print("\n----- Recording Metadata -----")

metadata_path = info_path / "path_mbid_ragaid.json"

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

print("Metadata type:", type(metadata).__name__)
print("Total metadata entries:", len(metadata))

print("\n----- Sample Metadata -----")

if isinstance(metadata, dict):

    pprint(list(metadata.items())[:3])

elif isinstance(metadata, list):

    pprint(metadata[:3])

print("\n----- Dataset Documentation -----")

documentation = (
    dataset_path.parent
    / "directory_structure.txt"
)

if documentation.exists():

    print(
        documentation.read_text(
            encoding="utf-8",
            errors="replace"
        )[:6000]
    )
