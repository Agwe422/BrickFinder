from pathlib import Path

from ultralytics import YOLO


DATA_DIR = "data/b200c_split"
PROJECT_DIR = "runs"
RUN_NAME = "b200c_yolo11n_cls_v2"

EPOCHS = 50
IMAGE_SIZE = 224
BATCH_SIZE = 32


def main():
    print("Loading pretrained YOLO11n classification model...")

    model = YOLO("yolo11n-cls.pt")

    print("\nStarting B200C classification training...")

    model.train(
        data=DATA_DIR,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=10,
        device="mps",
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=False
    )

    best_model_path = (
        Path(PROJECT_DIR) / "classify" / PROJECT_DIR / RUN_NAME / "weights" / "best.pt"
    )

    print("\nTraining complete.")
    print("Best model:", best_model_path)

    print("\nEvaluating on the held-out test dataset...")

    best_model = YOLO(str(best_model_path))

    metrics = best_model.val(
        data=DATA_DIR,
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device="mps"
    )

    print("\nTest evaluation complete.")
    print("Top-1 accuracy:", metrics.top1)
    print("Top-5 accuracy:", metrics.top5)


if __name__ == "__main__":
    main()
