"""A harder test set than the one the detector trained on: unseen fonts, tilted scans, noise, low resolution.

The training images are all straight, clean renders. Real submissions are photos and scans, so this set
checks how much of the accuracy survives conditions the model never saw.
"""
from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from .draw import FONT_DIR, render
from .generate import random_erd
from .schema import CLASS_ID

HELDOUT = ["heldout/shadows-into-light.ttf", "heldout/gloria-hallelujah.ttf", "heldout/merriweather.ttf"]


def _rotate(img, boxes, deg, fill):
    W, H = img.size
    out = img.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=fill)
    W2, H2 = out.size
    a = math.radians(-deg)
    cx, cy, cx2, cy2 = W / 2, H / 2, W2 / 2, H2 / 2
    for b in boxes:
        pts = [(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1)]
        rp = [(cx2 + (x - cx) * math.cos(a) - (y - cy) * math.sin(a), cy2 + (x - cx) * math.sin(a) + (y - cy) * math.cos(a)) for x, y in pts]
        b.x0, b.y0 = min(p[0] for p in rp), min(p[1] for p in rp)
        b.x1, b.y1 = max(p[0] for p in rp), max(p[1] for p in rp)
    return out


def build_stress(root: Path, n=60, seed=99):
    rng = random.Random(seed)
    img_dir, lbl_dir, txt_dir = root / "images", root / "labels", root / "text"
    for d in (img_dir, lbl_dir, txt_dir):
        d.mkdir(parents=True, exist_ok=True)
    made = 0
    while made < n:
        try:
            img, boxes = render(random_erd(rng), rng.randrange(10**9), fonts=HELDOUT)
        except ValueError:
            continue
        paper = img.getpixel((2, 2))
        img = _rotate(img, boxes, rng.uniform(-4, 4), paper)
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 0.85))
        W, H = img.size
        k = rng.uniform(0.55, 0.75)                      # low-resolution phone photo
        img = img.resize((int(W * k), int(H * k)), Image.BILINEAR).resize((W, H), Image.BILINEAR)
        arr = np.asarray(img).astype(np.float32) + np.random.default_rng(rng.randrange(10**6)).normal(0, 9, (H, W, 3))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=rng.randint(45, 70)); img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        stem = f"stress_{made:04d}"
        img.save(img_dir / f"{stem}.jpg", quality=92)
        (lbl_dir / f"{stem}.txt").write_text("\n".join(
            f"{CLASS_ID[b.cls]} {(b.x0 + b.x1) / 2 / W:.6f} {(b.y0 + b.y1) / 2 / H:.6f} {(b.x1 - b.x0) / W:.6f} {(b.y1 - b.y0) / H:.6f}" for b in boxes) + "\n")
        (txt_dir / f"{stem}.json").write_text(json.dumps([[b.cls, *b.text] for b in boxes]))
        made += 1
