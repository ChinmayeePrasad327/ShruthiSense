
import zipfile
import hashlib
from pathlib import Path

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

EXPECTED_SIZE = 3612501746

print("\n----- Dataset Verification -----")

if not zip_path.is_file():
    raise FileNotFoundError("Dataset archive not found")

actual_size = zip_path.stat().st_size

print("Expected size:", EXPECTED_SIZE)
print("Actual size:", actual_size)

if actual_size != EXPECTED_SIZE:
    raise ValueError("Incomplete dataset download")

print("File size verification: PASSED")

# Calculate MD5 checksum without loading
# the entire file into memory
print("\nCalculating checksum...")

with open(zip_path, "rb") as file:
    checksum = hashlib.file_digest(file, "md5").hexdigest()

print("MD5 checksum:", checksum)

# Verify ZIP archive
print("\nChecking ZIP integrity...")

with zipfile.ZipFile(zip_path, "r") as archive:

    files = archive.namelist()

    print("Total archive entries:", len(files))

    corrupted_file = archive.testzip()

    if corrupted_file is not None:
        raise ValueError(
            f"Corrupted file: {corrupted_file}"
        )

    print("ZIP integrity: PASSED")

    print("\n----- First 20 Archive Entries -----")

    for name in files[:20]:
        print(name)

    uncompressed_size = sum(
        item.file_size for item in archive.infolist()
    )

    print(
        "\nUncompressed size:",
        round(uncompressed_size / (1024 ** 3), 2),
        "GiB"
    )

print("\n----- Local Verification Completed -----")
