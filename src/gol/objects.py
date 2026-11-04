"""Object types (one per apgcode), object instances (one per object seen in a run), and the catalog."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional

from .life import to_rle

OBJECT_FIELDS = ["apgcode", "name", "kind", "period", "dx", "dy", "speed", "direction",
                 "min_pop", "max_pop", "bbox_w", "bbox_h", "rle"]
INSTANCE_FIELDS = ["run_id", "instance_id", "apgcode", "kind", "first_seen_gen", "end_gen", "x", "y",
                   "dx", "dy", "fate", "release_gen", "reinserted"]


@dataclass
class ObjectType:
    apgcode: str
    kind: str              # still | osc | ship
    period: int            # 1 for still lifes
    dx: int                # displacement per period, orientation-free: dx >= dy >= 0
    dy: int
    min_pop: int
    max_pop: int
    bbox_w: int
    bbox_h: int
    rle: str               # canonical phase, for drawing / decoding

    @property
    def name(self) -> Optional[str]:
        from .names import name_for
        return name_for(self.apgcode)

    @property
    def speed(self) -> Optional[str]:
        if self.kind != "ship":
            return None
        m = max(self.dx, self.dy)
        g = math.gcd(m, self.period)
        num, den = m // g, self.period // g
        return f"{'' if num == 1 else num}c/{den}"

    @property
    def direction(self) -> Optional[str]:
        if self.kind != "ship":
            return None
        if self.dy == 0:
            return "orthogonal"
        return "diagonal" if self.dx == self.dy else "oblique"

    def to_row(self) -> dict:
        return {"apgcode": self.apgcode, "name": self.name, "kind": self.kind, "period": self.period,
                "dx": self.dx, "dy": self.dy, "speed": self.speed, "direction": self.direction,
                "min_pop": self.min_pop, "max_pop": self.max_pop, "bbox_w": self.bbox_w,
                "bbox_h": self.bbox_h, "rle": self.rle}

    @classmethod
    def from_row(cls, r: dict) -> "ObjectType":
        return cls(r["apgcode"], r["kind"], int(r["period"]), int(r["dx"]), int(r["dy"]), int(r["min_pop"]),
                   int(r["max_pop"]), int(r["bbox_w"]), int(r["bbox_h"]), r["rle"])

    def write(self, table) -> None:
        table.append(self.to_row())


@dataclass
class ObjectInstance:
    """One object seen during one run. Positions are soup coordinates (0, 0 = centre of the starting board)."""
    instance_id: int
    otype: ObjectType
    first_seen_gen: int
    x: float               # bounding-box centre when first seen
    y: float
    dx: int                # actual displacement per period in this orientation (ships)
    dy: int
    cx: float = 0.0        # last known centre (for tracking)
    cy: float = 0.0
    w: int = 0
    h: int = 0
    last_gen: int = 0
    fate: str = "alive"    # alive -> remained | escaped | destroyed | in_flight
    end_gen: Optional[int] = None
    release_gen: Optional[int] = None
    reinserted: int = 0
    ghost: object = field(default=None, repr=False)

    @property
    def apgcode(self) -> str:
        return self.otype.apgcode

    def to_row(self, run_id: str) -> dict:
        return {"run_id": run_id, "instance_id": self.instance_id, "apgcode": self.apgcode,
                "kind": self.otype.kind, "first_seen_gen": self.first_seen_gen, "end_gen": self.end_gen,
                "x": round(self.x, 1), "y": round(self.y, 1), "dx": self.dx, "dy": self.dy, "fate": self.fate,
                "release_gen": self.release_gen, "reinserted": self.reinserted}

    def write(self, table, run_id: str) -> None:
        table.append(self.to_row(run_id))


class ObjectCatalog:
    """All distinct object types seen, keyed by apgcode. Merged across runs and workers."""

    def __init__(self):
        self.types: dict[str, ObjectType] = {}

    def add(self, otype: ObjectType) -> ObjectType:
        return self.types.setdefault(otype.apgcode, otype)

    def merge_rows(self, rows) -> None:
        for r in rows:
            if r["apgcode"] not in self.types:
                self.types[r["apgcode"]] = ObjectType.from_row(r)

    def __len__(self):
        return len(self.types)

    def rows(self):
        return [t.to_row() for t in sorted(self.types.values(), key=lambda t: t.apgcode)]

    def write(self, path) -> None:
        from .io import write_table
        write_table(path, OBJECT_FIELDS, self.rows())


def make_type(apg: str, kind: str, period: int, dx: int, dy: int, phases, canon_arr) -> ObjectType:
    pops = [int(p.sum()) for p in phases]
    ax, ay = sorted((abs(dx), abs(dy)), reverse=True)
    return ObjectType(apgcode=apg, kind=kind, period=period, dx=ax, dy=ay, min_pop=min(pops), max_pop=max(pops),
                      bbox_w=int(canon_arr.shape[1]), bbox_h=int(canon_arr.shape[0]), rle=to_rle(canon_arr))
