
from pathlib import Path
import random
import shutil

# Dataset locations
RAW_DIR = Path("dataset/raw")
TRAIN_DIR = Path("dataset/train")
VAL_DIR = Path("dataset/val")
TEST_DIR = Path("dataset/test")

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Reproducible random split
random.seed(42)

# Create output folders without deleting existing folders
for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Process each disease category
for class_dir in RAW_DIR.iterdir():

    if not class_dir.is_dir():
        continue

    images = [
        file for file in class_dir.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    splits = {
        TRAIN_DIR: images[:train_end],
        VAL_DIR: images[train_end:val_end],
        TEST_DIR: images[val_end:]
    }

    for destination, files in splits.items():
        class_output = destination / class_dir.name
        class_output.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy2(file, class_output / file.name)

    print(f"\n{class_dir.name}")
    print(f"Training: {len(splits[TRAIN_DIR])}")
    print(f"Validation: {len(splits[VAL_DIR])}")
    print(f"Testing: {len(splits[TEST_DIR])}")

print("\nDataset splitting completed successfully!")
