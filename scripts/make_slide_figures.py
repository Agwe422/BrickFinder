# Makes the charts and tables for the presentation's results slide, saved in results/slides/
# run from the repo folder after the 200-part model is trained and tested:
#   python scripts/make_slide_figures.py
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw

OUT = "results/slides"
RUN = "runs/all_parts_yolo11s"

# colors (checked for colorblind safety): blue = 200-part model, orange = older 10-part models
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "Helvetica", "Arial", "sans-serif"],
    "font.size": 13,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
    "figure.facecolor": "white",
})


def short(piece):
    return str(piece).split("_")[0]


def save(fig, name):
    fig.savefig(f"{OUT}/{name}")
    plt.close(fig)
    print("saved", f"{OUT}/{name}")


os.makedirs(OUT, exist_ok=True)
no_aug = pd.read_csv("results/initial_metrics.csv")
aug = pd.read_csv("results/augmented_full_metrics.csv")
full = pd.read_csv("results/all_parts_metrics.csv")
names = json.load(open("data/builds/parts.json"))  # part id -> LDraw name
parts = full[~full["piece"].isin(["all", "first 10 pieces"])].copy()
parts["piece"] = parts["piece"].astype(str)

MODELS = [
    ("10 parts, no augmentation", no_aug.iloc[-1]),
    ("10 parts + augmentation", aug.iloc[-1]),
    ("200 parts, scored on the same 10", full[full["piece"] == "first 10 pieces"].iloc[0]),
    ("200 parts, all parts", full[full["piece"] == "all"].iloc[0]),
]
COLS = ["precision", "recall", "mean IoU", "top-3", "mAP50", "mAP50-95"]

# 1. results table ------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 2.6))
ax.axis("off")
cells = [[name] + [f"{row[c]:.2f}" for c in COLS] for name, row in MODELS]
table = ax.table(cellText=cells, colLabels=["Model", "Precision", "Recall", "Mean IoU", "Top-3", "mAP50", "mAP50-95"],
                 loc="center", cellLoc="center", colLoc="center", colWidths=[0.34] + [0.11] * 6)
table.auto_set_font_size(False)
table.set_fontsize(13)
table.scale(1, 2.2)
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor(GRID)
    cell.visible_edges = "B"
    if c == 0:
        cell.set_text_props(ha="left")
        cell.PAD = 0.03
    if r == 0:
        cell.set_text_props(color=INK2, weight="bold")
        cell.set_edgecolor(AXIS)
    elif r == len(MODELS):  # the final model
        cell.set_text_props(weight="bold")
        cell.set_facecolor("#eef5fd")
save(fig, "1_results_table.png")

# 2. mAP50 for each model -----------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.2))
labels = ["10 parts\nno augmentation", "10 parts\n+ augmentation", "200 parts\nscored on the same 10",
          "200 parts\nall parts"]
values = [row["mAP50"] for _, row in MODELS]
colors = [ORANGE, ORANGE, BLUE, BLUE]
bars = ax.bar(labels, values, width=0.55, color=colors, edgecolor="white", linewidth=2)
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=15,
            weight="bold", color=INK)
ax.set_ylim(0, 1)
ax.set_ylabel("mAP50 on the 200 test images")
ax.grid(axis="x", visible=False)
ax.tick_params(axis="x", length=0, labelsize=12, labelcolor=INK)
ax.set_title("Augmentation helped, and 200 parts score as well as 10")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
          labels=["10-part models", "200-part model"], loc="upper left", frameon=False, ncol=2)
save(fig, "2_map50_by_model.png")

# 3. training curve -----------------------------------------------------------------------------------------
curve = pd.read_csv(f"{RUN}/results.csv")
curve.columns = curve.columns.str.strip()
fig, ax = plt.subplots(figsize=(10, 5.2))
for col, color, label in [("metrics/mAP50(B)", BLUE, "mAP50"), ("metrics/mAP50-95(B)", ORANGE, "mAP50-95")]:
    ax.plot(curve["epoch"], curve[col], color=color, linewidth=2.5)
    last = curve[col].iloc[-1]
    ax.text(curve["epoch"].iloc[-1] + 1.5, last, f"{label}  {last:.2f}", color=INK, va="center", fontsize=13,
            weight="bold")
ax.set_xlim(0, 100)
ax.set_ylim(0, 1)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation score (200 images)")
ax.set_title("200-part model: validation score while training")
ax.text(0, -0.2, "YOLO11s, 1024 px, RX 7900 GRE, about 2 hours", transform=ax.transAxes, color=INK2, fontsize=11)
save(fig, "3_training_curve.png")

# 4. how many parts score how well ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.2))
bins = [i / 20 for i in range(21)]
ax.hist(parts["mAP50"], bins=bins, color=BLUE, edgecolor="white", linewidth=2)
median = parts["mAP50"].median()
ax.axvline(median, color=INK, linewidth=1.5, linestyle="--")
ax.text(median - 0.01, ax.get_ylim()[1] * 0.97, f"median {median:.2f}", ha="right", va="top", fontsize=13,
        weight="bold")
ax.set_xlim(0, 1)
ax.set_xlabel("mAP50 for one part")
ax.set_ylabel("Number of parts")
ax.grid(axis="x", visible=False)
good = (parts["mAP50"] >= 0.7).sum()
great = (parts["mAP50"] >= 0.9).sum()
weak = (parts["mAP50"] < 0.5).sum()
ax.set_title(f"{good} of 200 parts score 0.70 or higher")
ax.text(0, -0.2, f"{great} parts score 0.90 or higher, {weak} score under 0.50", transform=ax.transAxes,
        color=INK2, fontsize=11)
save(fig, "4_part_scores.png")


# 5. easiest and hardest parts --------------------------------------------------------------------------------
def part_label(pid):
    name = names.get(pid, "")
    name = name.replace(" x ", "x")
    if len(name) > 30:
        name = name[:29] + "…"
    return f"{pid}  {name}"


fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharex=True)
for ax, rows, color, title in [(axes[0], parts.nlargest(8, "mAP50"), BLUE, "Easiest parts"),
                               (axes[1], parts.nsmallest(8, "mAP50").iloc[::-1], ORANGE, "Hardest parts")]:
    rows = rows.iloc[::-1] if title == "Easiest parts" else rows
    y = range(len(rows))
    ax.barh(list(y), rows["mAP50"], color=color, height=0.65, edgecolor="white", linewidth=2)
    ax.set_yticks(list(y), [part_label(p) for p in rows["piece"]], fontsize=11, color=INK)
    for yi, v in zip(y, rows["mAP50"]):
        ax.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=11, color=INK)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title)
    ax.set_xlabel("mAP50")
fig.tight_layout(w_pad=3)
save(fig, "5_easiest_hardest_parts.png")

# 6. small parts score worse ---------------------------------------------------------------------------------
boxes = pd.read_parquet("data/processed/lego_annotations.parquet")
boxes["size"] = ((boxes["xmax"] - boxes["xmin"]) * (boxes["ymax"] - boxes["ymin"])) ** 0.5 / 2  # px at 1024
size = boxes.groupby("part_id")["size"].median().rename("size").reset_index()
size["part_id"] = size["part_id"].astype(str)
sp = parts.merge(size, left_on="piece", right_on="part_id")
rho = sp["size"].rank().corr(sp["mAP50"].rank())  # spearman, without needing scipy
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.scatter(sp["size"], sp["mAP50"], s=45, color=BLUE, alpha=0.75, edgecolor="white", linewidth=1)
# labels go in the empty lower right, with a line to their dot
for pid, (tx, ty) in {"85861": (38, 0.10), "43093": (38, 0.20), "3004": (38, 0.30), "3001": (55, 0.80),
                      "3035": (75, 0.88)}.items():
    r = sp[sp["piece"] == pid]
    if len(r):
        ax.annotate(part_label(pid).replace("  ", " "), (r["size"].iloc[0], r["mAP50"].iloc[0]), xytext=(tx, ty),
                    fontsize=11, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8, shrinkA=2, shrinkB=4))
ax.set_ylim(0, 1.05)
ax.set_xlim(0, None)
ax.set_xlabel("Typical piece size at 1024 px (pixels across)")
ax.set_ylabel("mAP50")
ax.set_title("Smaller parts are harder to find")
ax.text(0, -0.2, f"Each dot is one of the 200 parts. Spearman correlation {rho:.2f}", transform=ax.transAxes,
        color=INK2, fontsize=11)
save(fig, "6_size_vs_score.png")

# 7. the original 10 parts: 10-part model vs 200-part model ---------------------------------------------------
aug10 = aug.iloc[:-1].assign(id=lambda d: d["piece"].map(short)).set_index("id")
full10 = parts.set_index("piece")
ids = list(aug10.index)[::-1]
fig, ax = plt.subplots(figsize=(10, 6))
y = range(len(ids))
h = 0.38
ax.barh([i + h / 2 for i in y], [aug10.loc[i, "mAP50"] for i in ids], height=h, color=ORANGE,
        edgecolor="white", linewidth=2, label="10-part model (+ augmentation)")
ax.barh([i - h / 2 for i in y], [full10.loc[i, "mAP50"] for i in ids], height=h, color=BLUE,
        edgecolor="white", linewidth=2, label="200-part model")
ax.set_yticks(list(y), [part_label(i) for i in ids], fontsize=11, color=INK)
ax.set_xlim(0, 1)
ax.set_xlabel("mAP50")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False)
ax.set_title("The original 10 parts, before and after adding the other 190", pad=36)
save(fig, "7_first_10_parts.png")

# 8. example: find one part in a test pile --------------------------------------------------------------------
from ultralytics import YOLO  # noqa: E402  (slow import, only needed here)

from common import iou, pick_device  # noqa: E402

# the plain brick or plate that shows up the most times in one test image (picked by count, not by how well
# the model does on it)
test_images = json.load(open("data/splits.json"))["test"]
test_boxes = boxes[boxes["image_filename"].isin(test_images)].assign(part_id=lambda d: d["part_id"].astype(str))
plain = [p for p, n in names.items() if n.startswith(("Brick ", "Plate ")) and " with " not in n]
counts = test_boxes[test_boxes["part_id"].isin(plain)].groupby(["image_filename", "part_id"]).size()
image_name, TARGET = counts.idxmax()
gt = test_boxes[(test_boxes["part_id"] == TARGET) & (test_boxes["image_filename"] == image_name)]
truth = gt[["xmin", "ymin", "xmax", "ymax"]].values.tolist()

model = YOLO(f"{RUN}/weights/best.pt")
cls = [k for k, v in model.names.items() if v == TARGET][0]
result = model.predict(f"data/raw/images/{image_name}", imgsz=1024, conf=0.25, max_det=1000, classes=[cls],
                       device=pick_device(), verbose=False)[0]
preds = result.boxes.xyxy.cpu().tolist()

img = Image.open(f"data/raw/images/{image_name}").convert("RGB")
draw = ImageDraw.Draw(img)


def box(b, color):
    # thick colored box with a dark edge so it shows up on any background after shrinking the image
    x1, y1, x2, y2 = b
    draw.rectangle([x1 - 14, y1 - 14, x2 + 14, y2 + 14], outline="#111111", width=18)
    draw.rectangle([x1 - 10, y1 - 10, x2 + 10, y2 + 10], outline=color, width=10)


found = set()
hits = 0
for p in preds:
    best = max(range(len(truth)), key=lambda i: iou(p, truth[i])) if truth else None
    ok = best is not None and iou(p, truth[best]) >= 0.5 and best not in found
    if ok:
        found.add(best)
        hits += 1
    box(p, "#00c853" if ok else "#ff1744")
for i, t in enumerate(truth):
    if i not in found:
        box(t, "#ffd600")
img = img.resize((1200, 1200), Image.LANCZOS)
fig, ax = plt.subplots(figsize=(8, 8.6))
ax.imshow(img)
ax.axis("off")
ax.set_title(f"\"Find it\": {names[TARGET].replace(' x ', 'x')} (part {TARGET}) in a test image")
ax.text(0, -0.04, f"green = correct ({hits})   red = wrong ({len(preds) - hits})   "
                  f"yellow = missed ({len(truth) - hits})", transform=ax.transAxes, fontsize=12, color=INK)
save(fig, "8_find_it_example.png")
