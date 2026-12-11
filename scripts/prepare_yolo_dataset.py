# Makes the YOLO dataset out of Briggs's cleaned annotations.
# Run this once from the repo folder after downloading the images:
#   python scripts/prepare_yolo_dataset.py              # all 200 B200 parts -> data/yolo_all
#   python scripts/prepare_yolo_dataset.py --parts 10   # just the 10 pieces of the first model -> data/yolo

import argparse
import json
import os
import random
from pathlib import Path

import pandas as pd

# the 10 pieces of the first model. with --parts 10 everything else in the pile is just background
PIECES_10 = ["3001", "3003", "3004", "3005", "3020", "3022", "3023", "3039", "3069b", "3062b"]
CLASS_NAMES_10 = [
    "3001_brick_2x4",
    "3003_brick_2x2",
    "3004_brick_1x2",
    "3005_brick_1x1",
    "3020_plate_2x4",
    "3022_plate_2x2",
    "3023_plate_1x2",
    "3039_slope_45_2x2",
    "3069b_tile_1x2",
    "3062b_round_brick_1x1",
]
IMG_SIZE = 2048  # all the B200 images are 2048x2048

parser = argparse.ArgumentParser()
parser.add_argument("--parts", choices=["all", "10"], default="all", help="train on all 200 parts or the first 10")
parser.add_argument("--out", help="where to make the dataset (default data/yolo_all, or data/yolo for --parts 10)")
args = parser.parse_args()

if not os.path.isdir("data/raw/images"):
    raise SystemExit("data/raw/images is missing. download the images first: bash scripts/download_data.sh")

df = pd.read_parquet("data/processed/lego_annotations.parquet")
if args.parts == "10":
    pieces, class_names = PIECES_10, CLASS_NAMES_10
    out = args.out or "data/yolo"
else:
    # every part in B200. the class name is just the part number, which is what the app expects
    pieces = sorted(df["part_id"].unique())
    class_names = pieces
    out = args.out or "data/yolo_all"
class_of = {p: i for i, p in enumerate(pieces)}

boxes = df[df["part_id"].isin(pieces)]
boxes_by_image = dict(list(boxes.groupby("image_filename")))
print("images:", df["image_filename"].nunique())
print(f"boxes for our {len(pieces)} pieces:", len(boxes))

# split the images 80/10/10. save the split so we always use the same one
if os.path.exists("data/splits.json"):
    with open("data/splits.json") as f:
        splits = json.load(f)
else:
    images = sorted(df["image_filename"].unique(), key=lambda name: int(name[:-4]))
    random.seed(0)
    random.shuffle(images)
    splits = {
        "seed": 0,
        "train": sorted(images[:1600], key=lambda name: int(name[:-4])),
        "val": sorted(images[1600:1800], key=lambda name: int(name[:-4])),
        "test": sorted(images[1800:], key=lambda name: int(name[:-4])),
    }
    with open("data/splits.json", "w") as f:
        json.dump(splits, f, indent=1)


def link(src, dst):
    # link to the image instead of copying it since the images are 14 GB.
    # windows can only make symlinks with developer mode on, hard links work there either way
    try:
        os.symlink(src, dst)
    except OSError:
        os.link(src, dst)


for split in ["train", "val", "test"]:
    os.makedirs(f"{out}/images/{split}", exist_ok=True)
    os.makedirs(f"{out}/labels/{split}", exist_ok=True)

    for name in splits[split]:
        dst = f"{out}/images/{split}/{name}"
        if not os.path.lexists(dst):
            link(os.path.abspath(f"data/raw/images/{name}"), dst)

        # YOLO label file: one line per piece -> class x_center y_center width height (0 to 1)
        lines = []
        if name in boxes_by_image:
            for row in boxes_by_image[name].itertuples():
                x = (row.xmin + row.xmax) / 2 / IMG_SIZE
                y = (row.ymin + row.ymax) / 2 / IMG_SIZE
                w = (row.xmax - row.xmin) / IMG_SIZE
                h = (row.ymax - row.ymin) / IMG_SIZE
                lines.append(f"{class_of[row.part_id]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        with open(f"{out}/labels/{split}/{name[:-4]}.txt", "w") as f:
            f.writelines(lines)

    print(split, len(splits[split]), "images")

# config file that tells YOLO where everything is. names are quoted so part numbers stay text, not numbers
with open(f"{out}/dataset.yaml", "w") as f:
    f.write(f"path: {Path(out).resolve().as_posix()}\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n")
    f.write("test: images/test\n")
    f.write("names:\n")
    for i, name in enumerate(class_names):
        f.write(f'  {i}: "{name}"\n')

print(f"made {out}/dataset.yaml with {len(class_names)} classes")
print(boxes["part_id"].value_counts())
