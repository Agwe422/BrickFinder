# runs the YOLO model on a pile photo and turns each box into a piece: part number + LDraw color code
#
# class names the app understands:
#   "3001_brick_2x4"  -> part 3001, no color (our first model)
#   "3001_m2"         -> part 3001, B200 color m2 (Bright Red)
# if the new model names its classes some other way, change parse_class_name()
import re
import threading

import torch
from ultralytics import YOLO

# B200 color ids -> official LEGO color ids (from data/raw/color-scheme.png)
B200_COLORS = {
    "m0": 24, "m1": 106, "m2": 21, "m3": 221, "m4": 23, "m5": 321, "m6": 326, "m7": 37, "m8": 119, "m9": 192,
    "m10": 18, "m11": 1, "m12": 329, "m13": 226, "m14": 222, "m15": 324, "m16": 102, "m17": 322, "m18": 323,
    "m19": 5, "m20": 283, "m21": 191, "m22": 124, "m23": 325, "m24": 212, "m25": 151, "m26": 138, "m27": 194,
    "m28": 268, "m29": 135, "m30": 28, "m31": 330, "m32": 312, "m33": 38, "m34": 199, "m35": 154, "m36": 140,
    "m37": 141, "m38": 308, "m39": 26,
}


class Detector:
    def __init__(self, weights, colors):
        self.model = YOLO(weights)
        self.img_size = self.model.overrides.get("imgsz", 1024)
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            # use the strongest real GPU. on AMD PCs the CPU's built-in graphics shows up too (as device 0 on ours)
            props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
            self.device = max(range(len(props)),
                              key=lambda i: (not getattr(props[i], "is_integrated", False), props[i].multi_processor_count))
        else:
            self.device = "cpu"
        # LEGO color id -> LDraw color code, using LDConfig.ldr
        self.lego_to_ldraw = {c["lego_id"]: code for code, c in colors.items() if c["lego_id"]}
        self.classes = {i: self.parse_class_name(name) for i, name in self.model.names.items()}
        self.parts = sorted({part for part, color in self.classes.values()})
        self.knows_color = any(color is not None for part, color in self.classes.values())
        self.lock = threading.Lock()  # only one photo on the GPU at a time

    def parse_class_name(self, name):
        part = name.split("_")[0]
        color = None
        m = re.search(r"_(m\d+)$", name)
        if m and m.group(1) in B200_COLORS:
            color = self.lego_to_ldraw.get(B200_COLORS[m.group(1)])
        return part, color

    def detect(self, image, conf=0.05):
        # image is a PIL image. returns every guess above conf, the app filters them later
        with self.lock:
            result = self.model.predict(image, imgsz=self.img_size, conf=conf, max_det=1000,
                                        device=self.device, verbose=False)[0]
        pieces = []
        for box, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
            part, color = self.classes[int(cls)]
            pieces.append({
                "part": part,
                "color": color,
                "conf": round(score, 3),
                "box": [round(v, 1) for v in box],
            })
        pieces.sort(key=lambda p: p["conf"], reverse=True)
        return pieces
