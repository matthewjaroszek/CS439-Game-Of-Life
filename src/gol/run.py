"""One run: simulate a starting board until every object is classified and guaranteed final."""
from __future__ import annotations
import hashlib
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage

from . import __version__
from .board import Board, BorderLimit
from .classifier import Classifier
from .config import RunConfig
from .ghost import Ghost, boxes_never_meet, dilated_hit, cells_close
from .initial_board import InitialBoard
from .objects import ObjectInstance

RUN_FIELDS = [
    "run_id", "board_id", "config_id", "size", "density", "seed",
    "end_type", "settle_gen", "gens_simulated", "timed_out", "board_period",
    "has_still", "has_osc", "has_ship",
    "num_objects", "objects_left", "num_escaped", "num_ship_crashes", "num_active_left",
    "init_pop", "final_pop", "peak_pop", "peak_gen",
    "final_border", "num_expansions", "periodic_check_failures", "runtime_sec", "code_version",
]
RUN_OBJECT_FIELDS = ["run_id", "apgcode", "fate", "count"]


def run_fields(cfg) -> list:
    """runs.csv columns for a config: one pop_<g> column per generation in cfg.record_pops (none if empty)."""
    i = RUN_FIELDS.index("peak_gen") + 1
    return RUN_FIELDS[:i] + [f"pop_{g}" for g in sorted(cfg.record_pops)] + RUN_FIELDS[i:]

END_TYPES = ["extinct", "still", "oscillating", "ships_only", "still+ships", "oscillating+ships", "timeout", "growth"]


@dataclass
class Candidate:
    gen: int
    period: int
    hash: str
    box: Optional[tuple]


@dataclass
class RunResult:
    run_row: dict
    run_object_rows: list
    instance_rows: list
    object_rows: list = field(default_factory=list)


def lcm(values):
    out = 1
    for v in values:
        out = out * v // math.gcd(out, v)
    return out


def union_box(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


_M64 = (1 << 64) - 1


def cells_hash64(xs: np.ndarray, ys: np.ndarray) -> int:
    """Order-independent 64-bit hash of a set of cells: sum of a mixed hash per cell (mod 2^64).
    Being a sum, the hash of (board + ships) minus the hash of the ships is the hash of the rest."""
    if xs.size == 0:
        return 0
    z = (xs.astype(np.int64).astype(np.uint64) << np.uint64(32)) ^ (ys.astype(np.int64).astype(np.uint64) & np.uint64(0xFFFFFFFF))
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return int(z.sum(dtype=np.uint64))


class Run:
    def __init__(self, initial: InitialBoard, config: RunConfig = RunConfig(), classifier: Classifier = None):
        self.initial = initial
        self.cfg = config
        self.classifier = classifier or Classifier.from_config(config)
        self.board: Board = None
        self.instances: list[ObjectInstance] = []
        self.ghosts: list[Ghost] = []
        self.next_id = 1
        self.candidate: Optional[Candidate] = None
        self.confirmed: Optional[Candidate] = None
        self.periodic_check_failures = 0
        self.num_active = 0
        self.gen = 0
        self.analyses = 0
        self.state_hashes: list[int] = []     # hash of board + ghost cells, every generation (for exact settle_gen)

    @property
    def run_id(self) -> str:
        return hashlib.sha1(f"{self.initial.board_id}|{self.cfg.config_id}".encode()).hexdigest()[:16]

    # ------------------------------------------------------------------ main loop
    def run(self) -> RunResult:
        t_start = time.perf_counter()
        cfg = self.cfg
        b = self.board = Board.from_config(self.initial.cells, cfg)
        pops = {}
        peak_pop, peak_gen = b.population(), 0
        init_pop = peak_pop
        end_type = None
        try:
            self._analyze(0)
            self._record_state(0)
            while True:
                if self._finished():
                    break
                if self.gen >= cfg.max_gens:
                    end_type = "timeout"
                    break
                b.ensure_margin()
                b.step()
                self.gen += 1
                g = self.gen
                if g % 4 == 0:
                    b.shrink()
                pop = b.population()
                if pop > peak_pop:
                    peak_pop, peak_gen = pop, g
                if g in cfg.record_pops:
                    pops[g] = pop
                if self.ghosts:
                    self._check_ghosts(g)
                if self.candidate is not None:
                    self._check_candidate(g)
                if g % cfg.analyze_every == 0:
                    self._analyze(g)
                self._record_state(g)
        except BorderLimit:
            end_type = "growth"
        return self._result(end_type, init_pop, peak_pop, peak_gen, pops, time.perf_counter() - t_start)

    def _record_state(self, g: int) -> None:
        b = self.board
        h = 0
        if b.window is not None:
            r0, r1, c0, c1 = b.window
            ys, xs = np.nonzero(b.arr[r0:r1, c0:c1])
            h = cells_hash64(xs + c0 + b.ox, ys + r0 + b.oy)
        for gh in self.ghosts:
            c = gh.cells_at(g)
            h += cells_hash64(c[:, 0], c[:, 1])
        self.state_hashes.append(h & _M64)

    def _exact_settle(self) -> int:
        """First generation from which the universe is exactly its final objects: everything left on the board
        repeats with the confirmed period and every escaped ship is where its straight-line motion puts it.
        For boards without ships this is the generation the whole board starts repeating."""
        H, G = self.state_hashes, len(self.state_hashes) - 1
        period = self.confirmed.period if self.confirmed is not None else 1
        ships = list(self.ghosts)

        def rest(g):
            h = H[g]
            for gh in ships:
                c = gh.cells_at(g)
                h -= cells_hash64(c[:, 0], c[:, 1])
            return h & _M64

        later = {}
        for g in range(G - period, -1, -1):
            if g + period not in later:
                later[g + period] = rest(g + period)
            r = rest(g)
            if r != later[g + period]:
                return g + 1
            later[g] = r
        return 0

    def _finished(self) -> bool:
        if self.board.empty and not self.ghosts:
            return True
        if self.confirmed is None:
            return False
        return self._ghosts_final()

    # ------------------------------------------------------------------ segmentation + classification
    def _components(self):
        xs, ys, sub, gx0, gy0 = self.board.live_cells()
        if xs.size == 0:
            return []
        m = self.cfg.merge_dist
        h, w = sub.shape
        d = np.zeros((h + m - 1, w + m - 1), bool)
        live = sub.astype(bool)
        for u in range(m):
            for v in range(m):
                d[u:u + h, v:v + w] |= live
        lab, n = ndimage.label(d, structure=np.ones((3, 3), int))
        ry, rx = np.nonzero(sub)
        labels = lab[ry, rx]
        order = np.argsort(labels, kind="stable")
        labels, rx, ry = labels[order], rx[order], ry[order]
        cuts = np.flatnonzero(np.diff(labels)) + 1
        return [(cx + gx0, cy + gy0) for cx, cy in zip(np.split(rx, cuts), np.split(ry, cuts))]

    def _analyze(self, gen: int) -> None:
        comps = self._components()
        self.analyses += 1
        # quick check most of the time; deep check periodically, or when only a few unknown pieces are left
        deep = self.analyses % self.cfg.deep_every == 0
        results = [self.classifier.classify(xs, ys, deep=deep) for xs, ys in comps]
        unknown = [i for i, r in enumerate(results) if r is None]
        if unknown and not deep and len(unknown) <= 2 and self.cfg.classify_gens > self.cfg.quick_gens:
            for i in unknown:
                results[i] = self.classifier.classify(*comps[i], deep=True)
        classified, active = [], 0
        for (xs, ys), res in zip(comps, results):
            if res is None:
                active += 1
            elif self.cfg.split_pseudo and res.otype.kind != "ship":
                classified.extend(self._split_pseudo(res, xs, ys))
            else:
                classified.append((res, xs, ys))
        self.num_active = active

        # --- match to existing on-board instances (persistent IDs) ---
        alive = [i for i in self.instances if i.fate == "alive" and i.ghost is None]
        pool: dict[str, list] = {}
        for inst in alive:
            pool.setdefault(inst.apgcode, []).append(inst)
        matched = set()
        current = []
        for res, xs, ys in classified:
            ot = res.otype
            best, best_d = None, math.inf
            for inst in pool.get(ot.apgcode, []):
                if id(inst) in matched:
                    continue
                elapsed = gen - inst.last_gen
                ex = inst.cx + (inst.dx * elapsed / ot.period if ot.kind == "ship" else 0)
                ey = inst.cy + (inst.dy * elapsed / ot.period if ot.kind == "ship" else 0)
                d = max(abs(ex - res.cx), abs(ey - res.cy))
                tol = 1 + 0.5 * max(res.w, res.h, inst.w, inst.h)
                if d <= tol and d < best_d:
                    best, best_d = inst, d
            if best is None:
                best = ObjectInstance(self.next_id, ot, gen, res.cx, res.cy, res.dx, res.dy)
                self.next_id += 1
                self.instances.append(best)
            matched.add(id(best))
            best.cx, best.cy, best.w, best.h, best.last_gen = res.cx, res.cy, res.w, res.h, gen
            best.dx, best.dy = res.dx, res.dy
            current.append((res, xs, ys, best))
        for inst in alive:
            if id(inst) not in matched:
                inst.fate, inst.end_gen = "destroyed", gen

        # --- release isolated ships as ghosts ---
        ships_on_board = 0
        for res, xs, ys, inst in current:
            if res.otype.kind != "ship":
                continue
            if self._isolated(xs, ys, self.cfg.release_margin):
                xy = np.stack([xs, ys], axis=1)
                self.board.set_cells(xy, 0)
                inst.ghost = Ghost(inst, res.phases, res.otype.period, res.dx, res.dy, res.x0, res.y0, gen)
                if inst.release_gen is None:
                    inst.release_gen = gen
                self.ghosts.append(inst.ghost)
            else:
                ships_on_board += 1

        # --- settled candidate: nothing active, no ships on the board ---
        if active or ships_on_board:
            self.candidate = None
            self.confirmed = None
        elif self.candidate is None and self.confirmed is None:
            periods = [r.otype.period for r, _, _, i in current if i.ghost is None]
            self.board.shrink()
            self.candidate = Candidate(gen, lcm(periods) if periods else 1, self.board.hash(), self.board.bbox())

    def _split_pseudo(self, res, xs, ys):
        """A still life / oscillator made of separate pieces that never interact (e.g. two blinkers two cells
        apart) is a pseudo-object. Split it into its parts, like Catagolue does. Parts = 8-connected pieces."""
        x0, y0 = int(xs.min()), int(ys.min())
        grid = np.zeros((int(ys.max()) - y0 + 1, int(xs.max()) - x0 + 1), np.uint8)
        grid[ys - y0, xs - x0] = 1
        lab, n = ndimage.label(grid, structure=np.ones((3, 3), int))
        if n < 2:
            return [(res, xs, ys)]
        parts = []
        for k in range(1, n + 1):
            py, px = np.nonzero(lab == k)
            pr = self.classifier.classify(px + x0, py + y0, deep=True)
            if pr is None or pr.otype.kind == "ship":
                return [(res, xs, ys)]
            parts.append((pr, px + x0, py + y0))
        # the parts evolving separately must reproduce the whole object, phase by phase
        L = lcm([res.otype.period] + [p[0].otype.period for p in parts])
        for g in range(L):
            whole = res.phases[g % res.otype.period] + np.array([res.x0, res.y0])
            union = np.concatenate([pr.phases[g % pr.otype.period] + np.array([pr.x0, pr.y0]) for pr, _, _ in parts])
            if set(map(tuple, whole.tolist())) != set(map(tuple, union.tolist())):
                return [(res, xs, ys)]
        return parts

    def _isolated(self, xs, ys, margin) -> bool:
        x0, x1, y0, y1 = int(xs.min()) - margin, int(xs.max()) + margin, int(ys.min()) - margin, int(ys.max()) + margin
        reg = self.board.region(x0, x1, y0, y1)
        reg[ys - y0, xs - x0] = 0
        return not reg.any()

    # ------------------------------------------------------------------ periodic confirmation
    def _check_candidate(self, g: int) -> None:
        c = self.candidate
        c.box = union_box(c.box, self.board.bbox())
        if g == c.gen + c.period:
            if self.board.hash() == c.hash:
                self.confirmed = c
            else:
                self.periodic_check_failures += 1
            self.candidate = None

    # ------------------------------------------------------------------ ghosts
    def _check_ghosts(self, g: int) -> None:
        reinsert = set()
        dist = self.cfg.ghost_margin - 1          # "within 2 cells" for ghost_margin 3
        cells = [gh.cells_at(g) for gh in self.ghosts]
        for i, (gh, c) in enumerate(zip(self.ghosts, cells)):
            x0, x1 = int(c[:, 0].min()) - dist, int(c[:, 0].max()) + dist
            y0, y1 = int(c[:, 1].min()) - dist, int(c[:, 1].max()) + dist
            reg = self.board.region(x0, x1, y0, y1)
            if reg.any() and dilated_hit(c, reg, x0, y0, dist):
                reinsert.add(i)
        for i in range(len(self.ghosts)):
            for j in range(i + 1, len(self.ghosts)):
                a, b = cells[i], cells[j]
                if (a[:, 0].min() - b[:, 0].max() > dist or b[:, 0].min() - a[:, 0].max() > dist or
                        a[:, 1].min() - b[:, 1].max() > dist or b[:, 1].min() - a[:, 1].max() > dist):
                    continue
                if cells_close(a, b, dist):
                    reinsert.update((i, j))
        if not reinsert:
            return
        keep = []
        for i, gh in enumerate(self.ghosts):
            if i in reinsert:
                self.board.set_cells(cells[i], 1)
                inst = gh.instance
                inst.ghost = None
                inst.reinserted += 1
                inst.cx = float(cells[i][:, 0].min() + cells[i][:, 0].max() + 1) / 2
                inst.cy = float(cells[i][:, 1].min() + cells[i][:, 1].max() + 1) / 2
                inst.last_gen = g
            else:
                keep.append(gh)
        self.ghosts = keep
        self.candidate = None
        self.confirmed = None

    def _ghosts_final(self) -> bool:
        """Every ghost provably never meets the (periodic) board or another ghost."""
        if not self.ghosts:
            return True
        m, t = self.cfg.ghost_margin, self.gen
        static = None
        if self.confirmed.box is not None:
            bx = self.confirmed.box
            static = (bx[0], bx[1], bx[2], bx[3], 0.0, 0.0, 0)
        boxes = [gh.motion_box() for gh in self.ghosts]
        for i, gb in enumerate(boxes):
            if static is not None and not boxes_never_meet(gb, static, m, t):
                return False
            for j in range(i + 1, len(boxes)):
                if not boxes_never_meet(gb, boxes[j], m, t):
                    return False
        return True

    # ------------------------------------------------------------------ results
    def _result(self, end_type, init_pop, peak_pop, peak_gen, pops, runtime) -> RunResult:
        g = self.gen
        timed_out = end_type in ("timeout", "growth")
        for inst in self.instances:
            if inst.fate == "alive":
                if inst.ghost is not None:
                    inst.fate = "in_flight" if timed_out else "escaped"
                else:
                    inst.fate = "remained"
                inst.end_gen = g
        final = [i for i in self.instances if i.fate in ("remained", "escaped", "in_flight")]
        left = [i for i in final if i.fate == "remained"]
        escaped = [i for i in final if i.fate in ("escaped", "in_flight")]
        kinds = {i.otype.kind for i in left}
        if end_type is None:
            if not left:
                end_type = "ships_only" if escaped else "extinct"
            else:
                end_type = "oscillating" if "osc" in kinds else "still"
                if escaped:
                    end_type += "+ships"
        settle_gen = None if (timed_out or end_type == "growth") else self._exact_settle()
        crashes = sum(1 for i in self.instances if i.otype.kind == "ship" and i.reinserted and i.fate == "destroyed")
        ib = self.initial
        run_row = {
            "run_id": self.run_id, "board_id": ib.board_id, "config_id": self.cfg.config_id,
            "size": ib.size, "density": ib.density, "seed": ib.seed,
            "end_type": end_type, "settle_gen": settle_gen, "gens_simulated": g,
            "timed_out": timed_out,
            "board_period": self.confirmed.period if (self.confirmed and not timed_out) else (1 if end_type in ("extinct", "ships_only") else None),
            "has_still": "still" in kinds, "has_osc": "osc" in kinds, "has_ship": bool(escaped) or "ship" in kinds,
            "num_objects": len(final), "objects_left": len(left), "num_escaped": len(escaped),
            "num_ship_crashes": crashes, "num_active_left": self.num_active if timed_out else 0,
            "init_pop": init_pop, "final_pop": self.board.population(), "peak_pop": peak_pop, "peak_gen": peak_gen,
            **{f"pop_{p}": pops.get(p) for p in sorted(self.cfg.record_pops)},
            "final_border": self.board.border, "num_expansions": self.board.expansions,
            "periodic_check_failures": self.periodic_check_failures, "runtime_sec": round(runtime, 4),
            "code_version": __version__,
        }
        counts = Counter((i.apgcode, "escaped" if i.fate == "in_flight" else i.fate) for i in final)
        run_objects = [{"run_id": self.run_id, "apgcode": a, "fate": f, "count": n} for (a, f), n in sorted(counts.items())]
        instance_rows = [i.to_row(self.run_id) for i in self.instances]
        object_rows = list({i.apgcode: i.otype.to_row() for i in self.instances}.values())
        return RunResult(run_row, run_objects, instance_rows, object_rows)

    def write(self, result: RunResult, tables) -> None:
        """tables: dict with 'runs', 'run_objects', 'object_instances' CsvTable objects."""
        tables["runs"].append(result.run_row)
        tables["run_objects"].extend(result.run_object_rows)
        tables["object_instances"].extend(result.instance_rows)
