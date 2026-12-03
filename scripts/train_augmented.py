import argparse
import json
import os

import pandas as pd
from ultralytics import YOLO


# Configuration
DATA = "data/yolo/dataset.yaml"
RUNS = os.path.abspath("runs")
RUN_NAME = "augmented_yolo11s_full"
IMG_SIZE = 1024
DEVICE = "mps"

PIECES = [
    "3001", "3003", "3004", "3005", "3020",
    "3022", "3023", "3039", "3069b", "3062b"
]

CONF = 0.25


def iou(a, b):
    """Calculate intersection over union for two bounding boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])

    if w <= 0 or h <= 0:
        return 0

    overlap = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    return overlap / (area_a + area_b - overlap)


def train(epochs):
    model = YOLO("yolo11s.pt")

    model.train(
        data=DATA,
        imgsz=IMG_SIZE,
        epochs=epochs,
        patience=10,
        batch=4,
        cache=False,
        device=DEVICE,
        project=RUNS,
        name=RUN_NAME,
        exist_ok=False,

        # Data augmentation
        mosaic=1.0,
        fliplr=0,
        flipud=0,
        degrees=0,
        scale=0.5,
        translate=0.1,
        hsv_h=0.01,
        hsv_s=0.2,
        hsv_v=0.2,
    )


def evaluate():
    best_weights = f"{RUNS}/{RUN_NAME}/weights/best.pt"
    model = YOLO(best_weights)

    metrics = model.val(
        data=DATA,
        split="test",
        imgsz=IMG_SIZE,
        batch=2,
        device=DEVICE,
        project=RUNS,
        name=RUN_NAME + "_test",
        exist_ok=False,
    )

    print("mAP50:", round(metrics.box.map50, 3))
    print("mAP50-95:", round(metrics.box.map, 3))

    # Load original annotations and test split
    df = pd.read_parquet("data/processed/lego_annotations.parquet")
    df = df[df["part_id"].isin(PIECES)]

    with open("data/splits.json") as f:
        test_images = json.load(f)["test"]

    stats = {
        p: {
            "tp": 0,
            "fp": 0,
            "real": 0,
            "ious": [],
            "top3": 0,
            "queries": 0,
        }
        for p in PIECES
    }

    # Evaluate each test image
    for index, name in enumerate(test_images):
        print(f"Evaluating image {index + 1}/{len(test_images)}")

        result = model.predict(
            f"data/yolo/images/test/{name}",
            imgsz=IMG_SIZE,
            conf=0.001,
            device=DEVICE,
            verbose=False,
        )[0]

        boxes = result.boxes.xyxy.tolist()
        confs = result.boxes.conf.tolist()
        classes = result.boxes.cls.tolist()

        for c, piece in enumerate(PIECES):
            s = stats[piece]

            real = df[df["image_filename"] == name]
            real = real[real["part_id"] == piece]
            real = real[
                ["xmin", "ymin", "xmax", "ymax"]
            ].values.tolist()

            s["real"] += len(real)

            guesses = [
                (conf, box)
                for box, conf, cls in zip(boxes, confs, classes)
                if int(cls) == c
            ]
            guesses.sort(key=lambda g: g[0], reverse=True)

            used = []

            for conf, box in guesses:
                if conf < CONF:
                    break

                best_iou = 0
                best_j = -1

                for j, r in enumerate(real):
                    if j not in used:
                        overlap = iou(box, r)

                        if overlap > best_iou:
                            best_iou = overlap
                            best_j = j

                if best_iou >= 0.5:
                    used.append(best_j)
                    s["tp"] += 1
                    s["ious"].append(best_iou)
                else:
                    s["fp"] += 1

            if len(real) > 0:
                s["queries"] += 1

                if any(
                    iou(box, r) >= 0.5
                    for conf, box in guesses[:3]
                    for r in real
                ):
                    s["top3"] += 1

    # Build per-piece metrics
    rows = []

    for c, piece in enumerate(PIECES):
        s = stats[piece]

        rows.append({
            "piece": model.names[c],
            "precision": s["tp"] / max(s["tp"] + s["fp"], 1),
            "recall": s["tp"] / s["real"],
            "mean IoU": sum(s["ious"]) / max(len(s["ious"]), 1),
            "top-3": s["top3"] / max(s["queries"], 1),
            "mAP50": metrics.box.ap50[c],
            "mAP50-95": metrics.box.ap[c],
        })

    # Calculate overall metrics
    tp = sum(s["tp"] for s in stats.values())
    fp = sum(s["fp"] for s in stats.values())
    real = sum(s["real"] for s in stats.values())

    ious = [
        value
        for s in stats.values()
        for value in s["ious"]
    ]

    top3 = sum(s["top3"] for s in stats.values())
    queries = sum(s["queries"] for s in stats.values())

    rows.append({
        "piece": "all",
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(real, 1),
        "mean IoU": sum(ious) / max(len(ious), 1),
        "top-3": top3 / max(queries, 1),
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map,
    })

    # Save results separately from the baseline
    table = pd.DataFrame(rows).round(3)

    os.makedirs("results", exist_ok=True)
    table.to_csv("results/augmented_full_metrics.csv", index=False)

    print("\nAugmented model results:")
    print(table.to_string(index=False))
    print("\nSaved to results/augmented_full_metrics.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )

    args = parser.parse_args()

    train(args.epochs)
    evaluate()
