"""Classify one isolated piece: simulate it alone and look for its starting shape to come back."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .apgcode import apgcode
from .life import step_free
from .objects import ObjectType, make_type


@dataclass
class Classified:
    otype: ObjectType
    phases: list          # list of (N, 2) int arrays of (x, y) relative to this piece's bbox origin, one per phase
    x0: int               # bbox origin in soup coordinates
    y0: int
    w: int
    h: int
    dx: int               # displacement per period in this exact orientation
    dy: int

    @property
    def cx(self):
        return self.x0 + self.w / 2

    @property
    def cy(self):
        return self.y0 + self.h / 2


class Classifier:
    """Caches results by exact shape, so each shape/phase/orientation is only simulated once per process."""

    def __init__(self, classify_gens=64, max_obj_cells=300, max_obj_span=64, cache_limit=200_000, quick_gens=None):
        self.classify_gens = classify_gens
        self.quick_gens = quick_gens or classify_gens
        self.max_obj_cells = max_obj_cells
        self.max_obj_span = max_obj_span
        self.cache_limit = cache_limit
        self.cache: dict = {}

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg.classify_gens, cfg.max_obj_cells, cfg.max_obj_span, quick_gens=cfg.quick_gens)

    def classify(self, xs: np.ndarray, ys: np.ndarray, deep: bool = True):
        """xs, ys: soup coordinates of one piece. Returns Classified, or None if it is not (yet) a stable object.
        deep=False only looks for periods up to quick_gens (much faster on chaotic pieces)."""
        if len(xs) > self.max_obj_cells:
            return None
        x0, y0 = int(xs.min()), int(ys.min())
        w, h = int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1
        if w > self.max_obj_span or h > self.max_obj_span:
            return None
        a = np.zeros((h, w), np.uint8)
        a[ys - y0, xs - x0] = 1
        key = (h, w, a.tobytes())
        gens = self.classify_gens if deep else self.quick_gens
        hit = self.cache.get(key)
        if hit is not None and (hit[0] is not None or hit[1] >= gens):
            entry = hit[0]
        else:
            entry = self._simulate(a, gens)
            if len(self.cache) > self.cache_limit:
                self.cache.clear()
            self.cache[key] = (entry, gens)
        if entry is None:
            return None
        otype, phases, dx, dy = entry
        return Classified(otype, phases, x0, y0, w, h, dx, dy)

    def _simulate(self, a: np.ndarray, gens: int):
        cur, ox, oy = a, 0, 0
        frames = [(a, 0, 0)]
        for g in range(1, gens + 1):
            cur, dr, dc = step_free(cur)
            oy += dr
            ox += dc
            if cur.size == 0:
                return None                               # dies: transient, not an object
            if cur.sum() > self.max_obj_cells or max(cur.shape) > self.max_obj_span:
                return None
            if cur.shape == a.shape and np.array_equal(cur, a):
                period, dx, dy = g, ox, oy               # translation only (no rotation) -> true period
                break
            frames.append((cur, ox, oy))
        else:
            return None                                   # never repeated: active / still evolving
        kind = "still" if period == 1 else ("osc" if dx == 0 and dy == 0 else "ship")
        arrays = [f[0] for f in frames]
        code, canon = apgcode(kind, period, arrays)
        otype = make_type(code, kind, period, dx, dy, arrays, canon)
        phases = []
        for f, fx, fy in frames:
            ry, rx = np.nonzero(f)
            phases.append(np.stack([rx + fx, ry + fy], axis=1).astype(np.int64))
        return otype, phases, dx, dy
