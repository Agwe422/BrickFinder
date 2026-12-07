# BrickFinder
Finding LEGO bricks from a pile

You give it a picture of a pile of LEGO and the piece you want, and it draws boxes around that piece.
See `CSC 4888 Project Proposal.pdf` for the full plan.

## First model

YOLO11s (pretrained on COCO) fine-tuned on the B200 LEGO detection dataset. That dataset is 2000 computer
rendered images (2048x2048) with 400 pieces each. For now we only train on 10 pieces; all the other parts are just background:

| Part | Piece | Part | Piece |
|---|---|---|---|
| 3001 | Brick 2x4 | 3022 | Plate 2x2 |
| 3003 | Brick 2x2 | 3023 | Plate 1x2 |
| 3004 | Brick 1x2 | 3039 | Slope 45 2x2 |
| 3005 | Brick 1x1 | 3069b | Tile 1x2 |
| 3020 | Plate 2x4 | 3062b | Round Brick 1x1 |

- No data augmentation yet. When we add it, don't flip the images: the dataset readme says some pieces
  have mirror image versions, so a flipped piece looks like a different piece.
- Images are shrunk to 1024 for training.
- Split is 1600 train / 200 val / 200 test images, saved in `data/splits.json`.
- The model only uses shape for now. The `color_id` values (`m0`-`m39`) match real LEGO colors in
  `data/raw/color-scheme.png` (for example `m2` is Bright Red), so we can add color later.

## Second dataset: B200C classification experiment

The B200C LEGO Classification Dataset contains synthetic, photo-realistic 64x64 images
organized by LEGO part ID. We downloaded 100 images for each of the same 10 target
parts used by the detector (1,000 images total).

Unlike the B200 detection dataset, B200C provides class labels but no bounding-box
annotations. Therefore, it cannot directly train the existing object detector. We
used it for a separate YOLO11n-cls image-classification experiment.

- Split: 700 train / 150 validation / 150 test images.
- Training: 50 epochs, 224x224 image size, batch size 32.
- Test Top-1 accuracy: 82.0%.
- Test Top-5 accuracy: 99.33%.
- Detailed metrics: `results/b200c_classification_metrics.csv`.
- Normalized confusion matrix: `results/b200c_classification_confusion_matrix.png`.

The test set contains only 15 images per class, so these results are preliminary.
This experiment demonstrates classification performance on individual cropped
pieces; integration with the pile-image detection workflow has not been tested.

Scripts:
- `scripts/download_b200c.py` downloads the selected B200C images.
- `scripts/prepare_b200c.py` creates the train/validation/test split.
- `scripts/train_classifier.py` trains and evaluates the YOLO11n classifier.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

## Run

```bash
bash scripts/download_data.sh            # downloads the images into data/raw (about 14 GB)
python scripts/prepare_yolo_dataset.py   # makes the YOLO labels and split in data/yolo
```

Then open `yolo_model.ipynb` with the `.venv` kernel. It trains the model, tests it on the test images,
and has a `find_piece()` function that draws boxes around a piece in an image. Training takes about
3 minutes per epoch on an M2 Max. The test results are saved to `results/initial_metrics.csv`.

## App

A local web app that walks you through building a real LEGO set:

1. **Scan your pile:** upload a photo and the detector boxes every piece it finds.
2. **Pick a build:** it suggests official LEGO sets you can build from those pieces ("ready to build") or
   are only a few pieces short of ("almost"). You can let it ignore colors if you don't mind swapping them.
3. **Build it:** a 3D view of each step (new pieces solid, older ones see-through) with the pieces you need.
   "Find it" boxes that piece in your photo, numbered from most to least sure. "Can't find it" shows the
   model's lower confidence guesses. "Got it" marks the piece as used so it isn't shown again.

Set up (one time):

```bash
python scripts/download_ldraw.py     # LDraw parts library + official set models (about 30 min, ~600 MB)
python scripts/prepare_builds.py     # turns the set models into step-by-step builds in data/builds
```

Run it:

```bash
python app/server.py                 # then open http://localhost:8001
# to use a different model:
BRICKFINDER_WEIGHTS=runs/some_run/weights/best.pt python app/server.py
```

How it works:

- The builds are LDraw copies of real LEGO sets from the
  [LDraw Official Model Repository](https://library.ldraw.org/omr). `prepare_builds.py` flattens each set into
  one list of steps (sub-assemblies come first, like in the real instructions), skips minifigs and stickers,
  and only keeps sets where every piece is one of the 200 B200 parts.
- The server only suggests sets where the loaded model knows every piece, so more sets show up as the model
  learns more parts. For now test mode is on, so every build shows up even if the model doesn't know its
  pieces. Turn it off with `BRICKFINDER_TEST_BUILDS=0 python app/server.py`.
- Part numbers: LDraw renamed some parts since B200 was made (3023 is now 3023b), and mold versions like
  3062a / 3062b look the same in a photo, so both are matched to the B200 part.
- Colors: the app reads the detector's class names. `3001_brick_2x4` means part 3001 with no color.
  `3001_m2` means part 3001 in B200 color m2 (Bright Red). B200 colors are turned into LDraw colors in
  `app/detector.py`. If the detector doesn't know colors, builds are matched on shape only.
- Files: `app/server.py` (FastAPI), `app/detector.py` (YOLO -> pieces), `app/static/` (the page; three.js
  is in `app/static/vendor` so it works offline).

## Licenses

- B200 LEGO detection dataset (Ronan Pickell): CC BY-SA 4.0
- Ultralytics YOLO: AGPL-3.0
- LDraw Parts Library: CC BY 2.0. LDraw OMR set models: CC BY 2.0 or 4.0 (the app shows each model's author)
- three.js: MIT
- LEGO® is a trademark of the LEGO Group, which does not sponsor or endorse this project
