
import zipfile
import shutil

from pathlib import Path
from tqdm import tqdm


project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root
    / "datasets"
    / "raw"
    / "compmusic_raga"
)

zip_path = (
    dataset_path
    / "Indian Art Music Raga Recognition Dataset (features).zip"
)

if not zip_path.is_file():
    raise FileNotFoundError("Dataset archive not found")

print("\n----- Carnatic Dataset Extraction -----")

with zipfile.ZipFile(zip_path, "r") as archive:

    # Select only relevant files
    selected_files = [
        item for item in archive.infolist()
        if not item.is_dir()
        and (
            item.filename.startswith("RagaDataset/Carnatic/")
            or item.filename in [
                "RagaDataset/directory_structure.txt",
                "RagaDataset/report.txt"
            ]
        )
    ]

    required_space = sum(
        item.file_size for item in selected_files
    )

    available_space = shutil.disk_usage(dataset_path).free

    print("Selected files:", len(selected_files))

    print(
        "Required storage:",
        round(required_space / (1024 ** 3), 2),
        "GiB"
    )

    print(
        "Available storage:",
        round(available_space / (1024 ** 3), 2),
        "GiB"
    )

    if available_space < required_space:
        raise RuntimeError("Insufficient disk space")

    for item in tqdm(
        selected_files,
        desc="Extracting Carnatic dataset",
        unit="file"
    ):
        archive.extract(item, dataset_path)

print("\n----- Extraction Completed -----")

carnatic_path = dataset_path / "RagaDataset" / "Carnatic"

print("Carnatic dataset location:", carnatic_path)

print("\n----- Available Directories -----")

for item in carnatic_path.iterdir():
    print(item.name)
