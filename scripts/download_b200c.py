import subprocess
from pathlib import Path

DATASET = "ronanpickell/b200c-lego-classification-dataset"

PIECES = [
    "3001", "3003", "3004", "3005", "3020",
    "3022", "3023", "3039", "3069b", "3062b"
]

IMAGES_PER_CLASS = 100
OUTPUT_DIR = Path("data/b200c")


def download_images():
    for piece in PIECES:
        print(f"\nDownloading images for piece {piece}...")

        piece_dir = OUTPUT_DIR / piece
        piece_dir.mkdir(parents=True, exist_ok=True)

        downloaded = len(list(piece_dir.rglob("*.jpg")))
        image_number = 0

        while downloaded < IMAGES_PER_CLASS:
            image_path = piece_dir / "64" / piece / f"{image_number}.jpg"

            if image_path.exists():
                image_number += 1
                continue

            result = subprocess.run(
                [
                    "kaggle", "datasets", "download", DATASET,
                    "--file", f"64/{piece}/{image_number}.jpg",
                    "--path", str(piece_dir),
                    "--unzip",
                    "--quiet"
                ],
                capture_output=True,
                text=True
            )

            if result.returncode == 0 and image_path.exists():
                downloaded += 1
                print(f"{piece}: {downloaded}/{IMAGES_PER_CLASS}")
            else:
                print(f"Skipping unavailable image: {piece}/{image_number}.jpg")

            image_number += 1

        print(f"Finished {piece}: {downloaded} images")


if __name__ == "__main__":
    download_images()
