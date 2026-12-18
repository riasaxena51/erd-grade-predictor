"""Stage 1 scoring exactly as the course defined it: bag-of-words precision/recall/F1, duplicates kept."""
from __future__ import annotations

from collections import Counter

from .schema import CLASSES

TYPE_WORDS = set(CLASSES)


def prf(pred: list[str], truth: list[str]) -> tuple[float, float, float]:
    A, B = Counter(pred), Counter(truth)
    inter = sum((A & B).values())
    p = inter / sum(A.values()) if A else (1.0 if not B else 0.0)
    r = inter / sum(B.values()) if B else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def od_bags(objs: list[list[str]]) -> list[str]:
    return [o[0] for o in objs]


def ocr_bags(objs: list[list[str]]) -> list[str]:
    return [w for o in objs for w in o[1:] if w not in TYPE_WORDS]


def stage1(pred: list[list[str]], truth: list[list[str]]) -> dict:
    op, orr, of = prf(od_bags(pred), od_bags(truth))
    tp, tr, tf = prf(ocr_bags(pred), ocr_bags(truth))
    overall = 2 * of * tf / (of + tf) if of + tf else 0.0
    return {"od_p": op, "od_r": orr, "od_f1": of, "ocr_p": tp, "ocr_r": tr, "ocr_f1": tf, "overall_f1": overall}
