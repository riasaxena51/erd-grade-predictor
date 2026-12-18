"""Draw an ERD as an image and return the exact box of every object.

Because the drawing code places every shape itself, the labels are exact: no hand labeling and no
student data. Styles vary on purpose (fonts, line widths, hand-drawn wobble, paper tint, blur, JPEG
artifacts) so the detector learns the shapes rather than one rendering.
"""
from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .schema import ERD, Entity, Relationship

FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
PRINT_FONTS = ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "LiberationSerif-Regular.ttf", "Poppins-Regular.ttf"]
HAND_FONTS = ["caveat.ttf", "kalam.ttf", "patrick-hand.ttf", "indie-flower.ttf", "ComicRelief-Regular.ttf"]


@dataclass
class Box:
    cls: str
    x0: float
    y0: float
    x1: float
    y1: float
    text: list[str]


class Pen:
    """Line drawing with an optional hand-drawn wobble."""

    def __init__(self, d: ImageDraw.ImageDraw, rng: random.Random, width: int, color, wobble: float):
        self.d, self.rng, self.w, self.c, self.wob = d, rng, width, color, wobble

    def line(self, p, q):
        if self.wob <= 0:
            self.d.line([p, q], fill=self.c, width=self.w)
            return
        n = max(2, int(math.dist(p, q) // 18))
        dx, dy = q[0] - p[0], q[1] - p[1]
        L = math.hypot(dx, dy) or 1
        nx, ny = -dy / L, dx / L
        pts = []
        for i in range(n + 1):
            t = i / n
            j = 0 if i in (0, n) else self.rng.uniform(-self.wob, self.wob)
            pts.append((p[0] + dx * t + nx * j, p[1] + dy * t + ny * j))
        self.d.line(pts, fill=self.c, width=self.w, joint="curve")

    def poly(self, pts):
        for i in range(len(pts)):
            self.line(pts[i], pts[(i + 1) % len(pts)])

    def ellipse(self, box):
        x0, y0, x1, y1 = box
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        pts = []
        for i in range(48):
            a = 2 * math.pi * i / 48
            j = self.rng.uniform(-self.wob, self.wob) * 0.5 if self.wob else 0
            pts.append((cx + (rx + j) * math.cos(a), cy + (ry + j) * math.sin(a)))
        self.d.line(pts + [pts[0]], fill=self.c, width=self.w, joint="curve")


def _text_size(font, s):
    b = font.getbbox(s)
    return b[2] - b[0], b[3] - b[1]


def _layout(erd: ERD, rng: random.Random, W: int, H: int):
    """Put entities on a 3x2 grid so that every relationship joins two neighbouring cells."""
    cols, rows = 3, 2
    cw, ch = W / cols, H / rows
    slots = {}
    # place entities by walking the relationship graph from a random start cell
    order = [erd.entities[0].name]
    adj = {e.name: [] for e in erd.entities}
    for r in erd.relationships:
        adj[r.a].append(r.b)
        adj[r.b].append(r.a)
    start = (rng.randrange(cols), rng.randrange(rows))
    slots[order[0]] = start
    queue = [order[0]]
    while queue:
        cur = queue.pop(0)
        for nb in adj[cur]:
            if nb in slots:
                continue
            cx, cy = slots[cur]
            free = [(cx + dx, cy + dy) for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]
                    if 0 <= cx + dx < cols and 0 <= cy + dy < rows and (cx + dx, cy + dy) not in slots.values()]
            if not free:
                raise ValueError("no room")
            slots[nb] = rng.choice(free)
            queue.append(nb)
    centers = {n: ((c + 0.5) * cw + rng.uniform(-18, 18), (r + 0.5) * ch + rng.uniform(-16, 16)) for n, (c, r) in slots.items()}
    return slots, centers


def render(erd: ERD, seed: int, size=None, fonts: list[str] | None = None) -> tuple[Image.Image, list[Box]]:
    rng = random.Random(seed)
    W, H = size or (rng.randint(900, 1120), rng.randint(620, 780))
    hand = rng.random() < 0.45
    font_path = FONT_DIR / rng.choice(fonts if fonts else (HAND_FONTS if hand else PRINT_FONTS))
    if fonts:
        hand = 'merriweather' not in str(font_path)
    fs = rng.randint(22, 27) if hand else rng.randint(17, 21)
    font = ImageFont.truetype(str(font_path), fs)
    bold = ImageFont.truetype(str(font_path), fs + 2)
    paper = (rng.randint(242, 255), rng.randint(240, 255), rng.randint(232, 252))
    ink = rng.choice([(20, 20, 20), (30, 34, 60), (10, 10, 10), (40, 40, 40)])
    img = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(img)
    pen = Pen(d, rng, rng.choice([1, 2, 2, 3]), ink, rng.uniform(1.0, 2.4) if hand else 0)

    slots, centers = _layout(erd, rng, W, H)
    pad = 10
    ebox = {}
    for e in erd.entities:
        header = e.name
        rows = [("PK" if i == 0 else "", a) for i, a in enumerate(e.attrs)]
        tw = max([_text_size(bold, header)[0]] + [_text_size(font, a)[0] + 42 for _, a in rows]) + 2 * pad
        lh = fs + 8
        hh = lh
        if fonts:   # held-out fonts have tall ascenders; size rows from the glyphs so text clears the lines
            lh = max(lh, font.getbbox('Hg')[3] + 6)
            hh = max(lh, bold.getbbox('Hg')[3] + 4)
        th = hh + 10 + len(rows) * lh + 8
        cx, cy = centers[e.name]
        ebox[e.name] = (cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2, rows, lh, hh)

    # relationship diamonds sit between their two entities; attribute ovals hang off them
    rshape = {}
    for r in erd.relationships:
        (ax, ay), (bx, by) = centers[r.a], centers[r.b]
        mx, my = (ax + bx) / 2, (ay + by) / 2
        horiz = abs(ax - bx) > abs(ay - by)
        tw, _ = _text_size(font, r.name)
        dw, dh = tw * 1.7 + 44, rng.randint(58, 72)
        rshape[r.name, r.a, r.b] = (mx, my, dw, dh, horiz)

    boxes: list[Box] = []
    # 1) connector lines underneath everything
    for r in erd.relationships:
        mx, my, dw, dh, horiz = rshape[r.name, r.a, r.b]
        for en in (r.a, r.b):
            x0, y0, x1, y1, *_ = ebox[en]
            ex, ey = (x0 + x1) / 2, (y0 + y1) / 2
            if horiz:
                p = (x1 if ex < mx else x0, ey)
                q = (mx - dw / 2 if ex < mx else mx + dw / 2, my)
            else:
                p = (ex, y1 if ey < my else y0)
                q = (mx, my - dh / 2 if ey < my else my + dh / 2)
            pen.line(p, q)
            if r.identifying and erd.entity(en).weak:   # total participation: double line
                off = 5
                pen.line((p[0] + (0 if horiz else off), p[1] + (off if horiz else 0)), (q[0] + (0 if horiz else off), q[1] + (off if horiz else 0)))
        for k, a in enumerate(r.attrs):
            tw, _ = _text_size(font, a)
            ow, oh = tw + 34, fs + 20
            if horiz:
                ox, oy = mx + (k - (len(r.attrs) - 1) / 2) * (ow + 12), my - dh / 2 - 46 - oh / 2
            else:
                ox, oy = mx + dw / 2 + 40 + ow / 2, my + (k - (len(r.attrs) - 1) / 2) * (oh + 12)
            pen.line((mx, my - dh / 2) if horiz else (mx + dw / 2, my), (ox, oy + oh / 2) if horiz else (ox - ow / 2, oy))
            rshape.setdefault(("oval", r.name, r.a, r.b), []).append((ox, oy, ow, oh, a))

    # 2) shapes, filled with paper colour so lines stop at their edges
    for e in erd.entities:
        x0, y0, x1, y1, rows, lh, hh = ebox[e.name]
        d.rectangle([x0, y0, x1, y1], fill=paper)
        pen.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        g = 0
        if e.weak:
            g = 6
            pen.poly([(x0 + g, y0 + g), (x1 - g, y0 + g), (x1 - g, y1 - g), (x0 + g, y1 - g)])
        hw, _ = _text_size(bold, e.name)
        d.text(((x0 + x1) / 2 - hw / 2, y0 + 6 + g / 2), e.name, font=bold, fill=ink)
        sep = y0 + hh + 8
        pen.line((x0 + g, sep), (x1 - g, sep))
        for i, (pk, a) in enumerate(rows):
            ty = sep + 6 + i * lh
            if pk:
                d.text((x0 + pad + g / 2, ty), "PK", font=font, fill=ink)
            d.text((x0 + pad + 38 + g / 2, ty), a, font=font, fill=ink)
        boxes.append(Box("weak_entity" if e.weak else "entity", x0, y0, x1, y1, [e.name] + (["PK"] + e.attrs if e.attrs else [])))

    for r in erd.relationships:
        mx, my, dw, dh, horiz = rshape[r.name, r.a, r.b]
        dia = [(mx, my - dh / 2), (mx + dw / 2, my), (mx, my + dh / 2), (mx - dw / 2, my)]
        d.polygon(dia, fill=paper)
        pen.poly(dia)
        if r.identifying:
            k = 0.78
            pen.poly([(mx, my - dh / 2 * k), (mx + dw / 2 * k, my), (mx, my + dh / 2 * k), (mx - dw / 2 * k, my)])
        tw, th = _text_size(font, r.name)
        d.text((mx - tw / 2, my - th / 2 - font.getbbox(r.name)[1]), r.name, font=font, fill=ink)
        boxes.append(Box("ident_relationship" if r.identifying else "relationship", mx - dw / 2, my - dh / 2, mx + dw / 2, my + dh / 2, [r.name]))
        for ox, oy, ow, oh, a in rshape.get(("oval", r.name, r.a, r.b), []):
            eb = (ox - ow / 2, oy - oh / 2, ox + ow / 2, oy + oh / 2)
            d.ellipse(eb, fill=paper)
            pen.ellipse(eb)
            tw, th = _text_size(font, a)
            d.text((ox - tw / 2, oy - th / 2 - font.getbbox(a)[1]), a, font=font, fill=ink)
            boxes.append(Box("rel_attr", *eb, [a]))

    # crop to the drawing plus a margin, so diagrams fill the frame like a real submission
    m = rng.randint(24, 70)
    cx0 = max(0, int(min(b.x0 for b in boxes)) - m); cy0 = max(0, int(min(b.y0 for b in boxes)) - m)
    cx1 = min(W, int(max(b.x1 for b in boxes)) + m); cy1 = min(H, int(max(b.y1 for b in boxes)) + m)
    img = img.crop((cx0, cy0, cx1, cy1))
    for b in boxes:
        b.x0 -= cx0; b.x1 -= cx0; b.y0 -= cy0; b.y1 -= cy0
    W, H = img.size

    # 3) scan-like finish
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(55, 92))
    img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    lw = pen.w + 2
    for b in boxes:
        b.x0, b.y0, b.x1, b.y1 = max(0, b.x0 - lw), max(0, b.y0 - lw), min(W, b.x1 + lw), min(H, b.y1 + lw)
    return img, boxes
