"""Make random ERDs and write them as a YOLO dataset plus course-format ground-truth text."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .draw import render
from .schema import CLASS_ID, ERD, Entity, Relationship
from .vocab import ENTITIES, REL_ATTRS, RELATIONSHIPS


def random_erd(rng: random.Random) -> ERD:
    n = rng.choice([2, 3, 3, 4, 4, 5])
    names = rng.sample(sorted(ENTITIES), n)
    ents = [Entity(nm, [ENTITIES[nm][0]] + rng.sample(ENTITIES[nm][1:], rng.randint(1, min(3, len(ENTITIES[nm]) - 1)))) for nm in names]
    rels = []
    used = set()
    for i in range(1, n):                      # a tree, so every entity is connected
        a = names[rng.randrange(i)]
        rn = rng.choice([r for r in RELATIONSHIPS if r not in used])
        used.add(rn)
        attrs = rng.sample(REL_ATTRS, rng.choice([0, 0, 1, 1, 2]))
        rels.append(Relationship(rn, a, names[i], attrs))
    if rng.random() < 0.5:                     # make one leaf a weak entity
        deg = {nm: 0 for nm in names}
        for r in rels:
            deg[r.a] += 1
            deg[r.b] += 1
        leaves = [r for r in rels if deg[r.b] == 1]
        if leaves:
            r = rng.choice(leaves)
            r.identifying = True
            r.attrs = []
            next(e for e in ents if e.name == r.b).weak = True
    return ERD(ents, rels)


def write_example(erd: ERD, seed: int, img_dir: Path, lbl_dir: Path | None, txt_dir: Path | None, stem: str):
    img, boxes = render(erd, seed)
    W, H = img.size
    img.save(img_dir / f"{stem}.jpg", quality=92)
    if lbl_dir:
        lines = []
        for b in boxes:
            cx, cy = (b.x0 + b.x1) / 2 / W, (b.y0 + b.y1) / 2 / H
            lines.append(f"{CLASS_ID[b.cls]} {cx:.6f} {cy:.6f} {(b.x1 - b.x0) / W:.6f} {(b.y1 - b.y0) / H:.6f}")
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    if txt_dir:
        (txt_dir / f"{stem}.json").write_text(json.dumps([[b.cls, *b.text] for b in boxes]))
    return img, boxes


def build_dataset(root: Path, n_train=600, n_val=100, n_test=60, seed=0):
    """train/val feed YOLO (Collection 1); test is the held-out check set with text truth (Collection 2)."""
    rng = random.Random(seed)
    for split, n in [("train", n_train), ("val", n_val), ("test", n_test)]:
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        txt_dir = root / "text" / split
        for d in (img_dir, lbl_dir, txt_dir):
            d.mkdir(parents=True, exist_ok=True)
        made = 0
        while made < n:
            erd = random_erd(rng)
            try:
                write_example(erd, rng.randrange(10**9), img_dir, lbl_dir, txt_dir, f"{split}_{made:04d}")
            except ValueError:      # layout had no room; draw another
                continue
            made += 1
    (root / "erd.yaml").write_text(
        f"path: {root.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: entity\n  1: weak_entity\n  2: relationship\n  3: ident_relationship\n  4: rel_attr\n")
