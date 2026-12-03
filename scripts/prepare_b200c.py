import random
import shutil
from pathlib import Path

SOURCE_DIR = Path("data/b200c")
OUTPUT_DIR = Path("data/b200c_split")

RANDOM_SEED = 42

TRAIN_COUNT = 70
VAL_COUNT = 15
TEST_COUNT = 15


def prepare_dataset():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. Remove or rename it before recreating."
        )

    random.seed(RANDOM_SEED)

    for piece_dir in sorted(SOURCE_DIR.iterdir()):
        if not piece_dir.is_dir():
            continue

        images = sorted(piece_dir.rglob("*.jpg"))
        random.shuffle(images)

        train_images = images[:TRAIN_COUNT]
        val_images = images[TRAIN_COUNT:TRAIN_COUNT + VAL_COUNT]
        test_images = images[TRAIN_COUNT + VAL_COUNT:]

        splits = {
            "train": train_images,
            "val": val_images,
            "test": test_images,
        }

        for split, split_images in splits.items():
            destination = OUTPUT_DIR / split / piece_dir.name
            destination.mkdir(parents=True, exist_ok=True)

            for image in split_images:
                shutil.copy2(image, destination / image.name)

        print(
            f"{piece_dir.name}: "
            f"{len(train_images)} train, "
            f"{len(val_images)} validation, "
            f"{len(test_images)} test"
        )

    print("\nDataset preparation complete.")


if __name__ == "__main__":
    prepare_dataset()
