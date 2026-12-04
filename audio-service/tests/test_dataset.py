
import mirdata

from pathlib import Path
from pprint import pprint
from importlib.metadata import version


# Resolve the project root
project_root = Path(__file__).resolve().parents[2]

dataset_path = (
    project_root
    / "datasets"
    / "raw"
    / "compmusic_raga"
)

# Initialize dataset
dataset = mirdata.initialize(
    "compmusic_raga",
    data_home=str(dataset_path)
)

print("\n----- Dataset Information -----")

print("Dataset name:", dataset.name)
print("mirdata version:", version("mirdata"))
print("Storage location:", dataset_path)

print("\n----- Download Information -----")

pprint(getattr(dataset, "_download_info", None))

print("\n----- Available Public Methods -----")

for attribute in dir(dataset):

    if not attribute.startswith("_"):
        print(attribute)

print("\n----- Download Instructions -----")

help(dataset.download)
