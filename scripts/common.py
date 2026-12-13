# helpers shared by the training scripts: picking the GPU and scoring a detector on the test images
import pandas as pd
import torch


def pick_device():
    # mac gpu, then an nvidia or amd gpu (AMD's ROCm builds of torch show up as cuda), then cpu
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        # use the strongest real GPU. on AMD PCs the CPU's built-in graphics shows up too (as device 0 on ours)
        props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
        return max(range(len(props)),
                   key=lambda i: (not getattr(props[i], "is_integrated", False), props[i].multi_processor_count))
    return "cpu"


def iou(a, b):
    # boxes are [x1, y1, x2, y2]
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    overlap = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def evaluate_per_part(model, metrics, annotations, test_images, image_dir, img_size, device, subsets=None, conf=0.25):
    """The metrics from our proposal for every piece the model knows, same as in yolo_model.ipynb:

    - precision / recall: only counts boxes the model is at least `conf` sure about. A box is correct if it's
      the right piece and overlaps a real one with IoU >= 0.5
    - mean IoU: how well the correct boxes line up with the real ones
    - top-3: for each test image and piece, is one of the model's 3 best guesses for that piece correct?

    metrics is what model.val(split="test") returned (for mAP). subsets is {"row name": [part ids]} to add
    total rows for a group of parts (like the first 10). Returns a table with one row per piece plus totals.
    """
    # the part number is the start of the class name ("3001_brick_2x4" or just "3001")
    pieces = [str(model.names[c]).split("_")[0] for c in range(len(model.names))]

    # real boxes for each (image, piece), grouped once up front (the full table has 800k rows)
    test = annotations[annotations["image_filename"].isin(test_images) & annotations["part_id"].isin(pieces)]
    real_boxes = {key: g[["xmin", "ymin", "xmax", "ymax"]].values.tolist()
                  for key, g in test.groupby(["image_filename", "part_id"])}

    stats = {p: {"tp": 0, "fp": 0, "real": 0, "ious": [], "top3": 0, "queries": 0} for p in pieces}
    for i, name in enumerate(test_images):
        print(f"\rscoring test image {i + 1}/{len(test_images)}", end="", flush=True)
        # conf=0.001 keeps the low confidence guesses too so we can rank them for top-3. each image has ~400
        # pieces, so keep plenty of boxes (YOLO only keeps 300 by default)
        result = model.predict(f"{image_dir}/{name}", imgsz=img_size, conf=0.001, max_det=3000,
                               device=device, verbose=False)[0]
        guesses_by_class = {}
        for box, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
            guesses_by_class.setdefault(int(cls), []).append((score, box))

        for c, piece in enumerate(pieces):
            s = stats[piece]
            real = real_boxes.get((name, piece), [])
            s["real"] += len(real)

            # the model's guesses for this piece, most confident first
            guesses = sorted(guesses_by_class.get(c, []), key=lambda g: g[0], reverse=True)

            # match each confident guess to the real box it overlaps most (each real box can only be used once)
            used = set()
            for score, box in guesses:
                if score < conf:
                    break
                best_iou, best_j = 0, -1
                for j, r in enumerate(real):
                    if j not in used:
                        overlap = iou(box, r)
                        if overlap > best_iou:
                            best_iou, best_j = overlap, j
                if best_iou >= 0.5:
                    used.add(best_j)
                    s["tp"] += 1
                    s["ious"].append(best_iou)
                else:
                    s["fp"] += 1

            if real:
                s["queries"] += 1
                if any(iou(box, r) >= 0.5 for _, box in guesses[:3] for r in real):
                    s["top3"] += 1
    print()

    # mAP per class from YOLO's own test run. ap50/ap are only listed for classes that show up in the test images
    ap50 = dict(zip(metrics.box.ap_class_index.tolist(), metrics.box.ap50.tolist()))
    ap = dict(zip(metrics.box.ap_class_index.tolist(), metrics.box.ap.tolist()))

    def row(label, parts):
        s = [stats[p] for p in parts]
        tp = sum(x["tp"] for x in s)
        fp = sum(x["fp"] for x in s)
        real = sum(x["real"] for x in s)
        ious = [v for x in s for v in x["ious"]]
        queries = sum(x["queries"] for x in s)
        classes = [pieces.index(p) for p in parts if pieces.index(p) in ap50]
        return {
            "piece": label,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(real, 1),
            "mean IoU": sum(ious) / max(len(ious), 1),
            "top-3": sum(x["top3"] for x in s) / max(queries, 1),
            "mAP50": sum(ap50[c] for c in classes) / max(len(classes), 1),
            "mAP50-95": sum(ap[c] for c in classes) / max(len(classes), 1),
        }

    rows = [row(str(model.names[c]), [p]) for c, p in enumerate(pieces)]
    for label, parts in (subsets or {}).items():
        rows.append(row(label, [p for p in parts if p in stats]))
    rows.append(row("all", pieces) | {"mAP50": metrics.box.map50, "mAP50-95": metrics.box.map})
    return pd.DataFrame(rows).round(3)
