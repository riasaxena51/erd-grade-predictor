"""Plain data structures for an ERD, shared by the generator, the pipeline and the grader."""
from __future__ import annotations

from dataclasses import dataclass, field

# Object classes, in the order YOLO uses them (class id = index).
CLASSES = ["entity", "weak_entity", "relationship", "ident_relationship", "rel_attr"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}


@dataclass
class Entity:
    name: str
    attrs: list[str]            # first attribute is the primary key
    weak: bool = False


@dataclass
class Relationship:
    name: str
    a: str                      # entity name
    b: str                      # entity name
    attrs: list[str] = field(default_factory=list)   # relationship attributes (ovals)
    identifying: bool = False   # connects an owner entity to a weak entity


@dataclass
class ERD:
    entities: list[Entity]
    relationships: list[Relationship]

    def entity(self, name: str) -> Entity:
        return next(e for e in self.entities if e.name == name)


def ground_truth_text(erd: ERD) -> list[list[str]]:
    """Expected OCR output in the course format: [type, word, word, ...] per object."""
    out: list[list[str]] = []
    for e in erd.entities:
        words = [e.name, "PK"] + e.attrs if e.attrs else [e.name]
        out.append(["weak_entity" if e.weak else "entity", *words])
    for r in erd.relationships:
        out.append(["ident_relationship" if r.identifying else "relationship", r.name])
        for a in r.attrs:
            out.append(["rel_attr", a])
    return out
