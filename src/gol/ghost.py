"""Ghost ships: spaceships taken off the board whose exact future is computed instead of simulated.

A spaceship is deterministic, so its cells at any generation follow from its phases and velocity. If anything
comes within 2 cells of a ghost (checked every generation), it is put back at its exact position and phase.
Because nothing was within 2 cells one generation earlier, the board and the ghost could not have influenced
each other yet, so re-insertion is exact (no approximation)."""
from __future__ import annotations
import math

import numpy as np


class Ghost:
    def __init__(self, instance, phases, period, dx, dy, x0, y0, t0):
        self.instance = instance
        self.phases = phases        # list of (N, 2) arrays relative to (x0, y0) at t0
        self.period = period
        self.dx, self.dy = dx, dy
        self.x0, self.y0, self.t0 = x0, y0, t0
        allp = np.concatenate(phases)
        self.ux0, self.uy0 = int(allp[:, 0].min()), int(allp[:, 1].min())   # union box over one period
        self.ux1, self.uy1 = int(allp[:, 0].max()), int(allp[:, 1].max())
        self.final = False

    def cells_at(self, t: int) -> np.ndarray:
        q, k = divmod(t - self.t0, self.period)
        return self.phases[k] + np.array([self.x0 + q * self.dx, self.y0 + q * self.dy])

    def motion_box(self):
        """(x0, x1, y0, y1, vx, vy, t_ref): a box that contains the ghost at every t >= t_ref when moved linearly."""
        ex, ey = abs(self.dx), abs(self.dy)
        return (self.x0 + self.ux0 - ex, self.x0 + self.ux1 + ex, self.y0 + self.uy0 - ey, self.y0 + self.uy1 + ey,
                self.dx / self.period, self.dy / self.period, self.t0)


def boxes_never_meet(a, b, margin: float, t_now: float) -> bool:
    """a, b: motion boxes (x0, x1, y0, y1, vx, vy, t_ref). True if, for every t >= t_now, the boxes stay more
    than `margin` apart on at least one axis (so their cells can never come within `margin`)."""
    lo, hi = t_now, math.inf
    for i0, i1, iv in ((0, 1, 4), (2, 3, 5)):
        # positions at t:  a_lo(t) = a[i0] + va (t - ta)
        va, vb = a[iv], b[iv]
        ca = -va * a[6]
        cb = -vb * b[6]
        # the boxes are "close" on this axis when a_lo - b_hi <= margin  AND  b_lo - a_hi <= margin
        for c, k in (((a[i0] + ca) - (b[i1] + cb) - margin, va - vb),
                     ((b[i0] + cb) - (a[i1] + ca) - margin, vb - va)):
            # close while c + k*t <= 0
            if k == 0:
                if c > 0:
                    return True
            elif k > 0:
                hi = min(hi, -c / k)
            else:
                lo = max(lo, -c / k)
    return lo > hi


def dilated_hit(cells_a: np.ndarray, grid: np.ndarray, gx0: int, gy0: int, dist: int) -> bool:
    """True if any live cell of `grid` (origin gx0, gy0) is within Chebyshev `dist` of a cell in cells_a."""
    h, w = grid.shape
    mask = np.zeros((h, w), bool)
    for x, y in cells_a:
        cx, cy = x - gx0, y - gy0
        r0, r1, c0, c1 = max(cy - dist, 0), min(cy + dist + 1, h), max(cx - dist, 0), min(cx + dist + 1, w)
        if r0 < r1 and c0 < c1:
            mask[r0:r1, c0:c1] = True
    return bool((mask & (grid > 0)).any())


def cells_close(a: np.ndarray, b: np.ndarray, dist: int) -> bool:
    """True if two cell sets come within Chebyshev `dist`."""
    x0 = min(a[:, 0].min(), b[:, 0].min()) - dist
    y0 = min(a[:, 1].min(), b[:, 1].min()) - dist
    x1 = max(a[:, 0].max(), b[:, 0].max()) + dist
    y1 = max(a[:, 1].max(), b[:, 1].max()) + dist
    grid = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    grid[b[:, 1] - y0, b[:, 0] - x0] = 1
    return dilated_hit(a, grid, x0, y0, dist)
