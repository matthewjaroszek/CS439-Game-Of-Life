"""The simulation universe: a numpy array that only steps the live region and grows when needed."""
from __future__ import annotations
import hashlib
import math

import numpy as np

from .life import neighbor_counts, rule


class BorderLimit(Exception):
    """Raised when the universe would have to grow past max_border_ratio."""


class Board:
    """Dead-edge universe. Coordinates exposed to the outside are soup coordinates (x right, y down,
    0,0 = centre of the starting board) and never change when the array grows."""

    def __init__(self, cells: np.ndarray, border_ratio=2.0, growth_factor=2.0, edge_margin=4, max_border_ratio=64.0):
        n = int(max(cells.shape))
        self.n = n
        self.growth_factor = growth_factor
        self.edge_margin = edge_margin
        pad = max(edge_margin + 2, int(math.ceil(n * border_ratio)))
        side = n + 2 * pad
        self.max_side = int(math.ceil(n * (1 + 2 * max_border_ratio)))
        self.arr = np.zeros((side, side), np.uint8)
        self.arr[pad:pad + cells.shape[0], pad:pad + cells.shape[1]] = cells
        self.ox = -(n // 2) - pad          # soup x of column 0
        self.oy = -(n // 2) - pad          # soup y of row 0
        self.expansions = 0
        self.window = None                 # (r0, r1, c0, c1), end-exclusive, superset of live cells
        self.shrink()

    @classmethod
    def from_config(cls, cells, cfg):
        return cls(cells, cfg.border_ratio, cfg.growth_factor, cfg.edge_margin, cfg.max_border_ratio)

    # ---- geometry ----
    @property
    def side(self) -> int:
        return self.arr.shape[0]

    @property
    def border(self) -> int:
        """Current padding on each side of the original board (cells)."""
        return (self.side - self.n) // 2

    def shrink(self) -> None:
        """Make window the exact bounding box of live cells."""
        if self.window is None:
            sub, r0, c0 = self.arr, 0, 0
        else:
            r0, r1, c0, c1 = self.window
            sub = self.arr[r0:r1, c0:c1]
        rows = np.flatnonzero(sub.any(axis=1))
        if rows.size == 0:
            self.window = None
            return
        cols = np.flatnonzero(sub.any(axis=0))
        self.window = (r0 + rows[0], r0 + rows[-1] + 1, c0 + cols[0], c0 + cols[-1] + 1)

    @property
    def empty(self) -> bool:
        return self.window is None

    def bbox(self):
        """Exact (x0, x1, y0, y1) inclusive in soup coordinates, or None."""
        self.shrink()
        if self.window is None:
            return None
        r0, r1, c0, c1 = self.window
        return (c0 + self.ox, c1 - 1 + self.ox, r0 + self.oy, r1 - 1 + self.oy)

    def _expand(self, min_side: int = 0) -> None:
        new_side = max(int(math.ceil(self.side * self.growth_factor)), min_side)
        new_side += (new_side - self.side) % 2          # keep growth symmetric
        if new_side > self.max_side:
            raise BorderLimit(f"universe would grow to {new_side} > {self.max_side}")
        off = (new_side - self.side) // 2
        new = np.zeros((new_side, new_side), np.uint8)
        new[off:off + self.side, off:off + self.side] = self.arr
        self.arr = new
        self.ox -= off
        self.oy -= off
        if self.window is not None:
            r0, r1, c0, c1 = self.window
            self.window = (r0 + off, r1 + off, c0 + off, c1 + off)
        self.expansions += 1

    def ensure_margin(self) -> None:
        """Grow the universe before any live cell reaches edge_margin of the edge."""
        if self.window is None:
            return
        m = self.edge_margin
        for attempt in range(2):
            r0, r1, c0, c1 = self.window
            if r0 >= m and c0 >= m and self.side - r1 >= m and self.side - c1 >= m:
                return
            if attempt == 0:
                self.shrink()
                if self.window is None:
                    return
        self._expand()

    def ensure_contains(self, x0, x1, y0, y1) -> None:
        m = self.edge_margin
        while True:
            c0, c1, r0, r1 = x0 - self.ox, x1 - self.ox, y0 - self.oy, y1 - self.oy
            if c0 >= m and r0 >= m and c1 < self.side - m and r1 < self.side - m:
                return
            need = 2 * max(-c0, -r0, c1 - self.side + 1, r1 - self.side + 1, 0) + 2 * m + self.side
            self._expand(min_side=need)

    # ---- simulation ----
    def step(self) -> None:
        if self.window is None:
            return
        r0, r1, c0, c1 = self.window
        sub = self.arr[r0 - 2:r1 + 2, c0 - 2:c1 + 2]
        new = rule(neighbor_counts(sub), sub[1:-1, 1:-1])
        self.arr[r0 - 1:r1 + 1, c0 - 1:c1 + 1] = new
        self.window = (r0 - 1, r1 + 1, c0 - 1, c1 + 1)

    def population(self) -> int:
        if self.window is None:
            return 0
        r0, r1, c0, c1 = self.window
        return int(self.arr[r0:r1, c0:c1].sum())

    def hash(self) -> str:
        """Hash of the live cells and their position (ghosts are not on the board, so they are excluded)."""
        self.shrink()
        if self.window is None:
            return "empty"
        r0, r1, c0, c1 = self.window
        h = hashlib.blake2b(digest_size=12)
        h.update(np.array([r0 + self.oy, c0 + self.ox, r1 - r0, c1 - c0], np.int64).tobytes())
        h.update(np.ascontiguousarray(self.arr[r0:r1, c0:c1]).tobytes())
        return h.hexdigest()

    # ---- cell access (soup coordinates) ----
    def live_cells(self):
        """(xs, ys, sub, x_origin, y_origin) for the live window."""
        self.shrink()
        if self.window is None:
            return np.array([], np.int64), np.array([], np.int64), np.zeros((0, 0), np.uint8), 0, 0
        r0, r1, c0, c1 = self.window
        sub = self.arr[r0:r1, c0:c1]
        ys, xs = np.nonzero(sub)
        return xs + c0 + self.ox, ys + r0 + self.oy, sub, c0 + self.ox, r0 + self.oy

    def region(self, x0, x1, y0, y1) -> np.ndarray:
        """Copy of the inclusive soup-coordinate box; zeros outside the array."""
        out = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        c0, c1, r0, r1 = x0 - self.ox, x1 - self.ox + 1, y0 - self.oy, y1 - self.oy + 1
        a0, a1, b0, b1 = max(r0, 0), min(r1, self.side), max(c0, 0), min(c1, self.side)
        if a0 < a1 and b0 < b1:
            out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = self.arr[a0:a1, b0:b1]
        return out

    def set_cells(self, xy: np.ndarray, value: int) -> None:
        if len(xy) == 0:
            return
        if value:
            self.ensure_contains(int(xy[:, 0].min()), int(xy[:, 0].max()), int(xy[:, 1].min()), int(xy[:, 1].max()))
        cols, rows = xy[:, 0] - self.ox, xy[:, 1] - self.oy
        self.arr[rows, cols] = value
        if value:
            box = (int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1)
            if self.window is None:
                self.window = box
            else:
                r0, r1, c0, c1 = self.window
                self.window = (min(r0, box[0]), max(r1, box[1]), min(c0, box[2]), max(c1, box[3]))
