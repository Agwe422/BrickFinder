# BrickFinder app server
# run from the repo folder:  python app/server.py   then open http://localhost:8001
#
# needs: data/builds (from scripts/prepare_builds.py) and the trained YOLO weights
import io
import json
import os
import uuid
from collections import Counter

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from detector import Detector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILDS_DIR = f"{ROOT}/data/builds"
# the model that knows all 200 parts (scripts/train_detector.py), or the first 10-piece model if that isn't trained yet
# use a different model with:  BRICKFINDER_WEIGHTS=path/to/best.pt python app/server.py
DEFAULT_WEIGHTS = f"{ROOT}/runs/all_parts_yolo11s/weights/best.pt"
if not os.path.exists(DEFAULT_WEIGHTS):
    DEFAULT_WEIGHTS = f"{ROOT}/runs/initial_yolo11s/weights/best.pt"
WEIGHTS = os.environ.get("BRICKFINDER_WEIGHTS", DEFAULT_WEIGHTS)

with open(f"{BUILDS_DIR}/builds.json") as f:
    BUILDS = {b["id"]: b for b in json.load(f)}
with open(f"{BUILDS_DIR}/parts.json") as f:
    PART_NAMES = json.load(f)
with open(f"{BUILDS_DIR}/colors.json") as f:
    COLORS = json.load(f)

detector = Detector(WEIGHTS, COLORS)
# test mode: show every build even if the model doesn't know all its pieces (like the first model, which only
# knows 10 parts). it's on by default only when the model is missing some parts. force it with
# BRICKFINDER_TEST_BUILDS=1 or 0
knows_every_part = all(p in detector.parts for b in BUILDS.values() for p, _, _ in b["pieces"])
TEST_BUILDS = os.environ.get("BRICKFINDER_TEST_BUILDS", "0" if knows_every_part else "1") == "1"
# only suggest builds where the detector could find every piece (unless testing)
if not TEST_BUILDS:
    BUILDS = {i: b for i, b in BUILDS.items() if all(p in detector.parts for p, _, _ in b["pieces"])}
print(f"loaded {os.path.relpath(WEIGHTS, ROOT)}: {len(detector.parts)} parts, "
      f"knows color: {detector.knows_color}, {len(BUILDS)} builds" + (" (test mode: showing all)" if TEST_BUILDS else ""))

scans = {}  # scan id -> jpeg bytes (the last few photos)

app = FastAPI()


@app.get("/")
def index():
    return FileResponse(f"{ROOT}/app/static/index.html")


@app.get("/api/info")
def info():
    return {
        "knows_color": detector.knows_color,
        "num_parts": len(detector.parts),
        "num_builds": len(BUILDS),
        "test_builds": TEST_BUILDS,
        "parts": PART_NAMES,
        "colors": {code: {"name": c["name"], "hex": c["hex"]} for code, c in COLORS.items()},
    }


@app.post("/api/scan")
def scan(photo: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(photo.file.read()))
        image = ImageOps.exif_transpose(image).convert("RGB")  # phone photos can be stored sideways
    except Exception:
        raise HTTPException(400, "that file isn't an image")

    pieces = detector.detect(image)

    # keep the photo (turned the right way) so the browser shows the same image the boxes are for
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    scan_id = uuid.uuid4().hex[:12]
    scans[scan_id] = buffer.getvalue()
    while len(scans) > 20:
        scans.pop(next(iter(scans)))

    return {"scan_id": scan_id, "width": image.width, "height": image.height, "pieces": pieces}


@app.get("/api/scan/{scan_id}.jpg")
def scan_image(scan_id: str):
    if scan_id not in scans:
        raise HTTPException(404, "photo not found, scan again")
    return Response(scans[scan_id], media_type="image/jpeg")


class Pile(BaseModel):
    pieces: list[list]  # [[part, color], ...] for every piece the user accepted
    color_swaps: bool = False  # True = any color of the right part is fine


@app.post("/api/suggest")
def suggest(pile: Pile):
    # count what's in the pile, then see how much of each build it covers
    use_color = detector.knows_color and not pile.color_swaps
    have = Counter((p, c if use_color else None) for p, c in pile.pieces)

    results = []
    for b in BUILDS.values():
        need = Counter()
        for p, c, n in b["pieces"]:
            need[(p, c if use_color else None)] += n
        missing = []
        for (p, c), n in need.items():
            if have[(p, c)] < n:
                missing.append([p, c, n - have[(p, c)]])
        num_missing = sum(n for _, _, n in missing)
        if num_missing > b["num_pieces"] * 0.25 and not TEST_BUILDS:
            continue  # too far off
        results.append({
            "id": b["id"],
            "name": b["name"],
            "theme": b["theme"],
            "year": b["year"],
            "num_pieces": b["num_pieces"],
            "num_steps": b["num_steps"],
            "missing": missing,
            "num_missing": num_missing,
        })

    # ready-to-build first, then fewest missing, then bigger builds
    results.sort(key=lambda r: (r["num_missing"], -r["num_pieces"]))
    return {"color_used": use_color, "builds": results[:60]}


@app.get("/api/builds/{build_id}")
def build(build_id: str):
    if build_id not in BUILDS:
        raise HTTPException(404, "no build with that id")
    return BUILDS[build_id]


app.mount("/static", StaticFiles(directory=f"{ROOT}/app/static"), name="static")
app.mount("/models", StaticFiles(directory=f"{BUILDS_DIR}/models"), name="models")
app.mount("/thumbs", StaticFiles(directory=f"{BUILDS_DIR}/thumbs"), name="thumbs")


@app.get("/LDConfig.ldr")
def ldconfig():
    return FileResponse(f"{ROOT}/data/ldraw/LDConfig.ldr")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
