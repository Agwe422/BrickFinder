# Trains YOLO11s to find all 200 B200 parts, then tests it on the test images.
# Run from the repo folder after  python scripts/prepare_yolo_dataset.py :
#
#   python scripts/train_detector.py                                           # the full run
#   python scripts/train_detector.py --epochs 1 --fraction 0.1 --name speed_test  # quick check of speed and memory
#   python scripts/train_detector.py --resume                                  # keep going after a crash
#   python scripts/train_detector.py --test-only runs/all_parts_yolo11s/weights/best.pt
#
# The best model is saved to runs/<name>/weights/best.pt and the test results to results/all_parts_metrics.csv

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO, settings

from common import evaluate_per_part, pick_device

DATA = "data/yolo_all/dataset.yaml"
RUNS = os.path.abspath("runs")  # YOLO needs the full path or it saves the run somewhere else
RESULTS = "results/all_parts_metrics.csv"
# each B200 image has ~400 pieces and YOLO only keeps 300 boxes by default, which would cap recall at 75%
MAX_DET = 1000
# the 10 pieces of the first model, so the results can be compared with results/augmented_full_metrics.csv
FIRST_10 = ["3001", "3003", "3004", "3005", "3020", "3022", "3023", "3039", "3069b", "3062b"]


def train(args, device):
    if args.resume:
        model = YOLO(f"{RUNS}/{args.name}/weights/last.pt")
        # batch and device can change on resume. YOLO accumulates gradients up to 64 images either way
        model.train(resume=True, batch=args.batch, device=device)
        return model.trainer.best

    model = YOLO(args.model)  # pretrained on COCO
    model.train(
        data=DATA,
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=15,  # stop early if the val score doesn't improve for 15 epochs
        batch=args.batch,
        workers=args.workers,
        fraction=args.fraction,  # use part of the train images (for quick tests)
        # keep the decoded images on disk (~24 GB) so each epoch skips decoding the big PNGs. "ram" would be
        # faster but on windows every dataloader worker gets its own copy, which doesn't fit in 32 GB
        cache="disk",
        max_det=MAX_DET,
        device=device,
        project=RUNS,
        name=args.name,
        exist_ok=False,
        # same augmentation as the augmented run (scripts/train_augmented.py), which beat no augmentation.
        # no flips: some pieces have mirror image versions, so a flipped piece looks like a different piece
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
    return model.trainer.best


def test(weights, args, device):
    model = YOLO(weights)
    run_name = Path(weights).parents[1].name

    metrics = model.val(
        data=DATA,
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        max_det=MAX_DET,
        device=device,
        project=RUNS,
        name=run_name + "_test",
        exist_ok=True,
    )
    print("mAP50:", round(metrics.box.map50, 3))
    print("mAP50-95:", round(metrics.box.map, 3))

    df = pd.read_parquet("data/processed/lego_annotations.parquet")
    with open("data/splits.json") as f:
        test_images = json.load(f)["test"]

    table = evaluate_per_part(
        model, metrics, df, test_images,
        image_dir=f"{Path(DATA).parent}/images/test",
        img_size=args.imgsz,
        device=device,
        subsets={"first 10 pieces": FIRST_10},
    )
    os.makedirs("results", exist_ok=True)
    table.to_csv(RESULTS, index=False)

    print(table.tail(2).to_string(index=False))
    print(f"\nall {len(table) - 2} parts saved to {RESULTS}")
    print("worst 10 parts by mAP50:")
    print(table.iloc[:-2].nsmallest(10, "mAP50")[["piece", "precision", "recall", "mAP50"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--model", default="yolo11s.pt", help="starting weights, e.g. yolo11m.pt for a bigger model")
    parser.add_argument("--imgsz", type=int, default=1024, help="the images are 2048x2048, 1024 is half size")
    # 4 like the augmented run. with mosaic some training images have 1000+ pieces, and matching boxes to that
    # many pieces needs a lot of GPU memory (batch 8 went past 16 GB at epoch 10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fraction", type=float, default=1.0, help="fraction of the train images to use")
    parser.add_argument("--name", default="all_parts_yolo11s", help="run folder in runs/")
    parser.add_argument("--resume", action="store_true", help="continue runs/<name> from its last epoch")
    parser.add_argument("--test-only", metavar="WEIGHTS", help="skip training and just test these weights")
    args = parser.parse_args()

    settings.update({"sync": False})  # turn off ultralytics usage stats
    device = pick_device()
    print("training on", device)
    if isinstance(device, int):
        # on windows the AMD driver lets torch use more memory than the GPU has by quietly borrowing system RAM.
        # that made training crawl and then crash ("unspecified launch failure"). with a cap torch gets a normal
        # out of memory error instead, and YOLO handles that by matching the boxes one image at a time
        torch.cuda.set_per_process_memory_fraction(0.9, device)

    weights = args.test_only or train(args, device)
    print("best model:", weights)
    test(weights, args, device)
