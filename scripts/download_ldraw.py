# downloads the LDraw parts library and the official LEGO set models (OMR) from library.ldraw.org
# run from the repo folder: python scripts/download_ldraw.py
import html
import json
import os
import re
import time
import urllib.request
import zipfile

SITE = "https://library.ldraw.org"
LDRAW_DIR = "data/ldraw"
OMR_DIR = "data/omr"
ZIP = "data/ldraw_complete.zip"


def get(url):
    # the site blocks python's default user agent, so give it a name
    req = urllib.request.Request(url, headers={"User-Agent": "brickfinder-class-project/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


# 1. parts library (about 140 MB zip)
if not os.path.exists(f"{LDRAW_DIR}/LDConfig.ldr"):
    os.makedirs("data", exist_ok=True)
    print("downloading the LDraw parts library...")
    with open(ZIP, "wb") as f:
        f.write(get(f"{SITE}/library/updates/complete.zip"))
    with zipfile.ZipFile(ZIP) as z:
        z.extractall("data")  # the zip has an "ldraw" folder inside
    os.remove(ZIP)
print("parts library is in", LDRAW_DIR)

# 2. list of every set in the OMR (25 sets per page)
os.makedirs(f"{OMR_DIR}/models", exist_ok=True)
os.makedirs(f"{OMR_DIR}/thumbs", exist_ok=True)

if os.path.exists(f"{OMR_DIR}/sets.json"):
    with open(f"{OMR_DIR}/sets.json") as f:
        sets = json.load(f)
else:
    sets = []
    page = 1
    while True:
        text = get(f"{SITE}/omr/sets?page={page}").decode("utf-8")
        found = 0
        for row in re.findall(r"<tr\b.*?</tr>", text, re.S):
            thumb = re.search(r"media/omr_models/(\d+)/conversions/([^\"?]+)-thumb\.png", row)
            if not thumb:
                continue
            cells = re.findall(r"<td\b.*?</td>", row, re.S)
            cells = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip() for c in cells]
            cells = [c for c in cells if c]
            sets.append({
                "set_num": cells[0],
                "name": cells[1],
                "theme": cells[2],
                "year": cells[3],
                "model_id": thumb.group(1),
                "file": thumb.group(2),
            })
            found += 1
        print(f"page {page}: {found} sets")
        if found == 0:
            break
        page += 1
        time.sleep(0.5)  # be nice to the server
    with open(f"{OMR_DIR}/sets.json", "w") as f:
        json.dump(sets, f, indent=1)
print(len(sets), "sets in the OMR")

# 3. the model files (.mpd) and thumbnails
for i, s in enumerate(sets):
    base = f"{SITE}/media/omr_models/{s['model_id']}/{s['file']}"
    path = f"{OMR_DIR}/models/{s['set_num']}.mpd"
    if not os.path.exists(path):
        for ext in [".mpd", ".ldr"]:
            try:
                data = get(base + ext)
                with open(path, "wb") as f:
                    f.write(data)
                break
            except Exception:
                pass
        else:
            print("could not download", s["set_num"])
        time.sleep(0.2)

    thumb_path = f"{OMR_DIR}/thumbs/{s['set_num']}.png"
    if not os.path.exists(thumb_path):
        try:
            with open(thumb_path, "wb") as f:
                f.write(get(f"{SITE}/media/omr_models/{s['model_id']}/conversions/{s['file']}-thumb.png"))
        except Exception:
            os.remove(thumb_path)
        time.sleep(0.2)

    if i % 100 == 0:
        print(f"{i}/{len(sets)} models downloaded")
print("done")
