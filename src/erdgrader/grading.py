"""Stage 2: predict grades for ungraded ERDs from the most similar graded ones, and flag disagreements.

Everything here works on the *extracted* structure (Module 1 + Module 2 output), never on the
generator's hidden truth, so it measures what the tool would actually see.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .schema import ERD, Entity, Relationship

# ---- the assignment: one question, one reference solution, one rubric ----------------------------
QUESTION = (
    "Design an ERD for an airline booking system. Airlines operate flights. Passengers book flights "
    "(record the booking date). Each ticket belongs to exactly one passenger and is identified through them."
)


def reference() -> ERD:
    return ERD(
        [Entity("airline", ["code", "name", "rating"]),
         Entity("flight", ["number", "origin", "destination", "departure"]),
         Entity("passenger", ["passport", "name", "email"]),
         Entity("ticket", ["seat", "price"], weak=True)],
        [Relationship("operates", "airline", "flight"),
         Relationship("books", "passenger", "flight", ["date"]),
         Relationship("holds", "passenger", "ticket", identifying=True)])


def rubric_score(erd: ERD) -> float:
    """Out of 20: entities 8, attributes 6, relationships 4.5, weak entity + identifying 1, rel attribute 0.5."""
    ref = reference()
    got = {e.name: e for e in erd.entities}
    s = 0.0
    n_attr = sum(len(e.attrs) for e in ref.entities)
    for e in ref.entities:
        if e.name in got:
            s += 2
            s += 6 / n_attr * len(set(e.attrs) & set(got[e.name].attrs))
    rels = {(r.name, frozenset((r.a, r.b))): r for r in erd.relationships}
    for r in ref.relationships:
        mine = rels.get((r.name, frozenset((r.a, r.b))))
        if mine:
            s += 1.5
            if r.attrs and set(r.attrs) <= set(mine.attrs):
                s += 0.5
            if r.identifying and mine.identifying and got.get("ticket") and got["ticket"].weak:
                s += 1.0
    return round(s, 2)


# ---- simulated students ---------------------------------------------------------------------------
WRONG_REL = {"operates": ["runs", "has"], "books": ["reserves", "takes"], "holds": ["owns", "has"]}
EXTRA_ATTRS = ["id", "phone", "status", "gate", "fare"]


def student_submission(rng: random.Random) -> ERD:
    """The reference solution with mistakes; weaker students make more of them."""
    skill = rng.betavariate(4, 2)
    p = 1 - skill
    ref = reference()
    ents = []
    for e in ref.entities:
        if rng.random() < p * 0.18 and e.name != "airline":
            continue                                           # forgot the entity
        attrs = [a for i, a in enumerate(e.attrs) if i == 0 or rng.random() > p * 0.55]
        if rng.random() < p * 0.4:
            attrs.append(rng.choice([x for x in EXTRA_ATTRS if x not in attrs]))
        weak = e.weak and rng.random() > p * 0.6                # drew ticket as a regular entity
        ents.append(Entity(e.name, attrs, weak))
    names = {e.name for e in ents}
    rels = []
    for r in ref.relationships:
        if r.a not in names or r.b not in names:
            continue
        if rng.random() < p * 0.25:
            continue                                           # left the relationship out
        name = rng.choice(WRONG_REL[r.name]) if rng.random() < p * 0.45 else r.name
        attrs = list(r.attrs) if rng.random() > p * 0.6 else []
        ident = r.identifying and any(e.name == "ticket" and e.weak for e in ents)
        rels.append(Relationship(name, r.a, r.b, attrs, ident))
    # keep the diagram connected for drawing: a forgotten link becomes a vague "has"
    def component(start):
        seen, todo = {start}, [start]
        while todo:
            cur = todo.pop()
            for r in rels:
                for x, y in ((r.a, r.b), (r.b, r.a)):
                    if x == cur and y not in seen:
                        seen.add(y)
                        todo.append(y)
        return seen

    filler = iter(["has", "relates", "uses"])
    main = component(ents[0].name)
    for e in ents:
        if e.name not in main:
            rels.append(Relationship(next(filler), ents[0].name if ents[0].name != "airline" or "flight" not in main else "flight", e.name))
            main = component(ents[0].name)
    return ERD(ents, rels)


# ---- features from extracted output, similarity, prediction -----------------------------------------
def tokens(extracted: list[list[str]]) -> set[str]:
    """Turn [[type, words...], ...] into comparable tokens: E:airline, A:airline.code, R:books, ..."""
    out = set()
    for obj in extracted:
        t, words = obj[0], [w for w in obj[1:] if w != "PK"]
        if not words:
            out.add(f"T:{t}")
            continue
        if t in ("entity", "weak_entity"):
            out.add(f"E:{words[0]}")
            if t == "weak_entity":
                out.add(f"W:{words[0]}")
            for a in words[1:]:
                out.add(f"A:{words[0]}.{a}")
        elif t == "relationship":
            out.add(f"R:{' '.join(words)}")
        elif t == "ident_relationship":
            out.add(f"I:{' '.join(words)}")
            out.add(f"R:{' '.join(words)}")
        else:
            out.add(f"RA:{' '.join(words)}")
    return out


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


@dataclass
class Prediction:
    sid: str
    predicted: float
    neighbours: list[tuple[str, float, float]]   # (graded id, similarity, its grade)


def predict(ungraded: dict[str, set], graded: dict[str, tuple[set, float]], k: int = 3) -> dict[str, Prediction]:
    """Similarity-weighted mean grade of the k most similar graded submissions."""
    out = {}
    for sid, toks in ungraded.items():
        sims = sorted(((g, jaccard(toks, gt), grade) for g, (gt, grade) in graded.items()), key=lambda x: -x[1])[:k]
        wsum = sum(s for _, s, _ in sims) or 1e-9
        out[sid] = Prediction(sid, round(sum(s * gr for _, s, gr in sims) / wsum, 2), sims)
    return out


def choose_k(graded: dict[str, tuple[set, float]], candidates=(1, 3, 5, 7)) -> tuple[int, dict[int, float]]:
    """Pick k by leave-one-out on the graded set only: predict each graded ERD from the other graded ones."""
    errs = {}
    for k in candidates:
        e = []
        for sid, (toks, grade) in graded.items():
            others = {o: v for o, v in graded.items() if o != sid}
            e.append(abs(predict({sid: toks}, others, k)[sid].predicted - grade))
        errs[k] = round(sum(e) / len(e), 3)
    return min(errs, key=errs.get), errs


# ---- a second predictor: learn which diagram parts the TA rewards ----------------------------------
class TokenRegression:
    """Ridge regression on yes/no features (is 'E:ticket' present? 'R:books'? ...), fit on the graded set.

    kNN copies a neighbour's grade; this learns how much each part of the diagram is worth, which is
    closer to how a rubric works.
    """

    def __init__(self, alphas=(0.1, 0.3, 1.0, 3.0, 10.0)):
        self.alphas = alphas

    def _X(self, toks):
        import numpy as np
        return np.array([[1.0 if v in t else 0.0 for v in self.vocab] for t in toks])

    def fit(self, graded: dict[str, tuple[set, float]]):
        from sklearn.linear_model import RidgeCV
        self.vocab = sorted(set().union(*[t for t, _ in graded.values()]))
        X = self._X([t for t, _ in graded.values()])
        self.model = RidgeCV(alphas=self.alphas).fit(X, [g for _, g in graded.values()])
        return self

    def predict(self, ungraded: dict[str, set]) -> dict[str, float]:
        p = self.model.predict(self._X(list(ungraded.values())))
        return {s: round(float(min(20, max(0, v))), 2) for s, v in zip(ungraded, p)}

    def top_weights(self, n=8):
        w = sorted(zip(self.vocab, self.model.coef_), key=lambda x: -abs(x[1]))[:n]
        return [(t, round(float(c), 2)) for t, c in w]


def cv_mae(graded: dict[str, tuple[set, float]], method: str, k: int = 1, folds: int = 5, seed: int = 0) -> float:
    """5-fold cross-validated error on the graded set only, used to choose the method."""
    ids = sorted(graded)
    random.Random(seed).shuffle(ids)
    errs = []
    for f in range(folds):
        test = ids[f::folds]
        train = {s: graded[s] for s in ids if s not in test}
        if method == "knn":
            p = {s: v.predicted for s, v in predict({s: graded[s][0] for s in test}, train, k).items()}
        else:
            p = TokenRegression().fit(train).predict({s: graded[s][0] for s in test})
        errs += [abs(p[s] - graded[s][1]) for s in test]
    return round(sum(errs) / len(errs), 3)
