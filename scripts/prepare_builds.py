# turns the official LEGO set models (from download_ldraw.py) into builds the app can use
# run from the repo folder: python scripts/prepare_builds.py
#
# for every set it:
#   - flattens the model into one list of steps (sub-models get built first, like in the real instructions)
#   - counts the pieces it needs (part + color)
#   - keeps the set only if the detector could find all of its pieces (the 200 B200 parts)
#   - writes a packed .ldr file with every part shape inside it, so the 3D viewer doesn't need the whole library
import json
import os
import re
import shutil
from collections import Counter

import numpy as np
import pandas as pd

LDRAW = "data/ldraw"
OMR = "data/omr"
OUT = "data/builds"

# parts the detector can know about (the 200 parts in B200)
KNOWN_PARTS = set(pd.read_parquet("data/processed/lego_annotations.parquet")["part_id"].unique())

# minifigs and stickers aren't found in the pile, so builds skip them
SKIP_WORDS = ["Minifig", "Sticker"]


# ---------- LDraw library ----------

def library_path(ref):
    # ref is like "3001.dat", "s/3001s01.dat" or "48/4-4edge.dat"
    for folder in ["parts", "p", "p/8" if ref.startswith("8/") else None]:
        if folder is None:
            continue
        name = ref[2:] if folder == "p/8" else ref
        path = f"{LDRAW}/{folder}/{name}"
        if os.path.exists(path):
            return path
    return None


library_cache = {}


def read_library_file(ref):
    if ref not in library_cache:
        path = library_path(ref)
        if path is None:
            library_cache[ref] = None
        else:
            with open(path, encoding="utf-8", errors="replace") as f:
                library_cache[ref] = [line.strip() for line in f]
    return library_cache[ref]


def part_title(lines):
    # first line is like "0 Brick  2 x  4"
    return re.sub(r"\s+", " ", lines[0][2:]).strip() if lines else ""


def real_part(ref):
    # follows "~Moved to" parts and alias parts to the part they point to
    for _ in range(5):
        lines = read_library_file(ref)
        if lines is None:
            return ref
        title = part_title(lines)
        refs = [line.split(None, 14)[14] for line in lines if line.startswith("1 ")]
        alias = any("Alias" in line for line in lines if line.startswith("0 !LDRAW_ORG"))
        if (title.startswith("~Moved to") or alias) and len(refs) == 1:
            ref = refs[0].replace("\\", "/").lower()
        else:
            return ref
    return ref


# ---------- LDraw colors ----------

colors = {}
with open(f"{LDRAW}/LDConfig.ldr", encoding="utf-8") as f:
    lego_id = None
    for line in f:
        m = re.search(r"LEGOID\s+(\d+)", line)
        if m:
            lego_id = int(m.group(1))
        m = re.match(r"0 !COLOUR (\S+)\s+CODE\s+(\d+)\s+VALUE\s+(#\w+)", line.strip())
        if m:
            colors[m.group(2)] = {"name": m.group(1).replace("_", " "), "hex": m.group(3), "lego_id": lego_id}
            lego_id = None


# ---------- reading and flattening a model ----------

def read_model(path):
    # returns {file name: lines} and the name of the main model
    files = {}
    main = None
    current = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("0 FILE "):
                current = line[7:].strip().lower()
                files[current] = []
                main = main or current
            elif line.startswith("0 NOFILE"):
                current = None
            elif current is not None:
                files[current].append(line)
            elif main is None:  # plain .ldr file with no FILE lines
                files.setdefault("main.ldr", []).append(line)
    return files, main or "main.ldr"


def is_part_file(lines):
    for line in lines:
        if line.startswith("0 !LDRAW_ORG"):
            return "Part" in line or "Shortcut" in line
    return False


def flatten(files, name, matrix, color, steps, depth=0):
    # adds the steps of this model to `steps`. each step is a list of (ref, color, matrix)
    current = []
    for line in files[name]:
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0] == "0" and tokens[1] in ("STEP", "ROTSTEP"):
            if current:
                steps.append(current)
                current = []
        elif len(tokens) >= 15 and tokens[0] == "1":
            c = color if tokens[1] == "16" else tokens[1]
            x, y, z, a, b, cc, d, e, f, g, h, i = [float(t) for t in tokens[2:14]]
            local = np.array([[a, b, cc, x], [d, e, f, y], [g, h, i, z], [0, 0, 0, 1]])
            ref = line.split(None, 14)[14].replace("\\", "/").lower()
            full = matrix @ local
            if ref in files and not is_part_file(files[ref]) and depth < 20:
                # sub-model: its steps come first, then this step carries on
                flatten(files, ref, full, c, steps, depth + 1)
            else:
                current.append((ref, c, full))
    if current:
        steps.append(current)


# ---------- packing ----------

def loader_name(ref):
    # the name three.js LDrawLoader looks for (it adds these folders itself)
    if ref.startswith("s/"):
        return "parts/" + ref
    if ref.startswith("48/"):
        return "p/" + ref
    return ref


def pack(main_lines, files, refs):
    # main model first, then every file it needs as "0 FILE" sections
    out = ["0 FILE main.ldr"] + main_lines
    done = set()
    todo = list(refs)
    while todo:
        ref = todo.pop()
        if ref in done:
            continue
        done.add(ref)
        lines = files.get(ref) or read_library_file(ref)
        if lines is None:
            continue
        out.append("0 FILE " + loader_name(ref))
        for line in lines:
            if line.startswith("1 "):
                todo.append(line.split(None, 14)[14].replace("\\", "/").lower())
            if line:
                out.append(line)
    return "\n".join(out) + "\n"


def num(v):
    text = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def base_name(part):
    # mold versions of a part (3062a / 3062b) look the same in a photo, so treat them as one piece
    m = re.fullmatch(r"(\d+)[a-z]", part)
    return m.group(1) if m else part


# B200 uses some old part numbers (LDraw renamed 3023 to 3023b, 4073 to 6141, ...)
# so map the current LDraw number back to the B200 one
TO_B200 = {}
for p in KNOWN_PARTS:
    TO_B200[base_name(p)] = p
    TO_B200[base_name(real_part(p + ".dat")[:-4])] = p


# ---------- main ----------

with open(f"{OMR}/sets.json") as f:
    sets = json.load(f)

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/models")
os.makedirs(f"{OUT}/thumbs")

builds = []
skipped = Counter()
blockers = Counter()

for s in sets:
    path = f"{OMR}/models/{s['set_num']}.mpd"
    if not os.path.exists(path):
        skipped["no file"] += 1
        continue
    files, main = read_model(path)
    steps = []
    flatten(files, main, np.eye(4), "16", steps)

    # drop minifigs and stickers, look up what each piece really is
    # each piece is (LDraw file, B200 part number or None, color, matrix)
    clean_steps = []
    missing_files = False
    for step in steps:
        clean = []
        for ref, color, matrix in step:
            lines = files.get(ref) or read_library_file(ref)
            if lines is None:
                missing_files = True
                continue
            title = part_title(lines)
            if any(title.startswith(w) or title.startswith("~" + w) for w in SKIP_WORDS):
                continue
            part_file = real_part(ref) if ref not in files else ref
            part_id = part_file[:-4] if part_file.endswith(".dat") else part_file
            clean.append((part_file, TO_B200.get(base_name(part_id)), color, matrix))
        if clean:
            clean_steps.append(clean)

    pieces = Counter((p, c) for step in clean_steps for _, p, c, _ in step)
    if missing_files or not pieces:
        skipped["missing part files"] += 1
        continue
    unknown = {f for step in clean_steps for f, p, _, _ in step if p is None}
    if unknown:
        skipped["has parts the detector doesn't know"] += 1
        blockers.update(unknown)
        continue
    if any(c not in colors for _, c in pieces):
        skipped["odd colors"] += 1
        continue

    # flattened model for the viewer, with a STEP line between steps
    main_lines = [f"0 {s['name']}", "0 Name: main.ldr", "0 !LDRAW_ORG Model"]
    step_list = []
    for n, step in enumerate(clean_steps):
        if n > 0:
            main_lines.append("0 STEP")
        for part_file, _, color, m in step:
            values = [m[0, 3], m[1, 3], m[2, 3], *m[:3, :3].flatten()]
            main_lines.append(f"1 {color} " + " ".join(num(v) for v in values) + f" {part_file}")
        counts = Counter((p, c) for _, p, c, _ in step)
        step_list.append([[p, c, n_] for (p, c), n_ in counts.items()])
    main_lines.append("0 STEP")

    # B200 part number -> LDraw file, so the app can find the 3D shape of each piece
    part_files = {p: f[:-4] for step in clean_steps for f, p, _, _ in step}

    refs = {f for step in clean_steps for f, _, _, _ in step}
    with open(f"{OUT}/models/{s['set_num']}.ldr", "w") as f:
        f.write(pack(main_lines, files, refs))

    # who made the LDraw model (the license says to credit them)
    authors = [line[9:].strip() for line in files[main] if line.startswith("0 Author:")]
    if os.path.exists(f"{OMR}/thumbs/{s['set_num']}.png"):
        shutil.copy(f"{OMR}/thumbs/{s['set_num']}.png", f"{OUT}/thumbs/{s['set_num']}.png")

    builds.append({
        "id": s["set_num"],
        "name": s["name"],
        "theme": s["theme"],
        "year": s["year"],
        "author": authors[0] if authors else "unknown",
        "num_pieces": sum(pieces.values()),
        "num_steps": len(step_list),
        "pieces": [[p, c, n] for (p, c), n in sorted(pieces.items())],
        "steps": step_list,
        "part_files": part_files,
    })

builds.sort(key=lambda b: b["num_pieces"])
with open(f"{OUT}/builds.json", "w") as f:
    json.dump(builds, f)

# names for every part the detector knows, like "Brick 2 x 4"
part_names = {p: part_title(read_library_file(real_part(p + ".dat"))) for p in sorted(KNOWN_PARTS)}
with open(f"{OUT}/parts.json", "w") as f:
    json.dump(part_names, f, indent=1)
with open(f"{OUT}/colors.json", "w") as f:
    json.dump(colors, f, indent=1)

print(len(builds), "builds kept out of", len(sets), "sets")
for reason, n in skipped.most_common():
    print(f"  skipped {n}: {reason}")
print("parts that kept the most sets out:")
for f, n in blockers.most_common(15):
    print(f"  {n:4d} sets: {f} {part_title(read_library_file(f) or [''])}")
