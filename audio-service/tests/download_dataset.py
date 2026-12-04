
import mirdata
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root
    / "datasets"
    / "raw"
    / "compmusic_raga"
)

dataset_path.mkdir(parents=True, exist_ok=True)

dataset = mirdata.initialize(
    "compmusic_raga",
    data_home=str(dataset_path)
)

print("Dataset:", dataset.name)
print("Storage location:", dataset_path)
print("License:", dataset.license)

print("\n----- Available Resources -----")

for key, remote in dataset.remotes.items():
    print(key, ":", remote)

confirmation = input(
    "\nDownload available dataset resources? (y/n): "
)

if confirmation.strip().lower() == "y":

    print("\n----- Download Started -----")

    dataset.download(
        force_overwrite=False,
        cleanup=True
    )

    print("\n----- Download Completed -----")

else:
    print("Download cancelled.")
