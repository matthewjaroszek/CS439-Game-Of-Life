"""Plan and run a batch of random boards, writing all CSVs into data/<name>/.

Planning
  * total_runs is a target for the folder (per config_id). Already-finished runs count toward it, so the same
    command both starts and resumes a batch; raise total_runs to add more.
  * Runs per size ~ size ** size_weight (largest-remainder rounding), then split evenly across densities.
  * Seeds count up per size, shared across densities: a new board gets (highest seed used for that size) + 1.
    Seeds of runs lost when quitting are simply skipped (gaps are harmless, every row stores its seed).
  * Work is ordered so every (size, density) progresses at the same rate: stopping at any point leaves a
    smaller but balanced dataset.

Random mode (size_range + density_range set)
  * Each new board gets a size drawn uniformly from [min, max] (integers) and a density drawn uniformly from
    [min, max]. The draws are seeded by (sample_seed, runs already done), so resuming is reproducible.
  * Seeds still count up per size from the highest seed used.

Quitting
  * Ctrl+C (or SIGTERM, or creating a file named STOP in the batch folder) finishes the runs in progress, writes
    them and exits. Ctrl+C a second time quits immediately (in-progress runs are lost, data stays valid).
  * runs.csv is written last for each run, so a row there means the run is complete. On start, half-written
    lines and rows of unfinished runs at the end of the other CSVs are removed.
"""
from __future__ import annotations
import csv
import json
import math
import os
import signal
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

from .config import BatchConfig, RunConfig
from .initial_board import InitialBoard, FIELDS as BOARD_FIELDS
from .io import CsvTable, read_rows
from .objects import ObjectCatalog, INSTANCE_FIELDS
import numpy as np

from .run import Run, RUN_OBJECT_FIELDS, run_fields
from . import __version__

_classifier = None   # one cache per worker process


def _init_worker():
    # Workers ignore Ctrl+C / SIGTERM; the main process decides when to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def _work(task):
    global _classifier
    cfg_dict, size, density, seed = task
    cfg = RunConfig.from_dict(cfg_dict)
    from .classifier import Classifier
    if _classifier is None:
        _classifier = Classifier.from_config(cfg)
    ib = InitialBoard(size, density, seed)
    result = Run(ib, cfg, _classifier).run()
    return ib.to_row(), result


# ---------------------------------------------------------------- planning

def allocate(batch: BatchConfig) -> dict:
    """Runs per density for each size: {size: n}. Total = sum(n) * len(densities)."""
    nd = len(batch.densities)
    units = batch.total_runs // nd                      # one unit = one run at every density
    w = [s ** batch.size_weight for s in batch.sizes]
    raw = [units * wi / sum(w) for wi in w]
    per = [math.floor(r) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - per[i]), -batch.sizes[i]))
    for i in order[: units - sum(per)]:
        per[i] += 1
    return {s: max(n, batch.min_per_density) for s, n in zip(batch.sizes, per)}


def _key(size, density):
    return int(size), round(float(density), 6)


def scan_existing(out: Path, config_id: str):
    """Done counts per (size, density) for this config_id, highest seed per size, and the ids already present."""
    done, max_seed, run_ids, board_ids = {}, {}, set(), set()
    for r in read_rows(out / "runs.csv"):
        run_ids.add(r["run_id"])
        board_ids.add(r["board_id"])
        s, seed = int(r["size"]), int(r["seed"])
        if seed >= 0:
            max_seed[s] = max(max_seed.get(s, -1), seed)
        if r["config_id"] == config_id:
            k = _key(r["size"], r["density"])
            done[k] = done.get(k, 0) + 1
    for r in read_rows(out / "initial_boards.csv"):       # never reuse a seed, even of an unfinished run
        s, seed = int(r["size"]), int(r["seed"])
        if seed >= 0:
            max_seed[s] = max(max_seed.get(s, -1), seed)
    return done, max_seed, run_ids, board_ids


def plan_tasks(cfg: RunConfig, batch: BatchConfig, per_density: dict, done: dict, max_seed: dict) -> list:
    """Missing runs, balanced so every combo advances at the same fraction of its target."""
    items = []
    for s in batch.sizes:
        for d in batch.densities:
            target, have = per_density[s], done.get((s, d), 0)
            for k in range(have, target):
                items.append(((k + 1) / target, s, d))
    items.sort(key=lambda t: (t[0], batch.sizes.index(t[1]), batch.densities.index(t[2])))
    next_seed = {s: max(max_seed.get(s, -1) + 1, batch.seed_start) for s in batch.sizes}
    tasks, cfg_dict = [], cfg.to_dict()
    for _, s, d in items:
        tasks.append((cfg_dict, s, d, next_seed[s]))
        next_seed[s] += 1
    return tasks


def _in_range(batch: BatchConfig, size, density) -> bool:
    lo, hi = batch.size_range
    dlo, dhi = batch.density_range
    return lo <= size <= hi and dlo <= density <= dhi


def plan_random(cfg: RunConfig, batch: BatchConfig, done: dict, max_seed: dict) -> list:
    """Random mode: total_runs boards with size ~ U{min..max} and density ~ U[min, max]."""
    have = sum(n for (s, d), n in done.items() if _in_range(batch, s, d))
    rng = np.random.default_rng([batch.sample_seed, have])
    lo, hi = batch.size_range
    dlo, dhi = batch.density_range
    next_seed = {}
    tasks, cfg_dict = [], cfg.to_dict()
    for _ in range(max(0, batch.total_runs - have)):
        s = int(rng.integers(lo, hi + 1))
        d = round(float(rng.uniform(dlo, dhi)), 6) if dhi > dlo else dlo
        if s not in next_seed:
            next_seed[s] = max(max_seed.get(s, -1) + 1, batch.seed_start)
        tasks.append((cfg_dict, s, d, next_seed[s]))
        next_seed[s] += 1
    return tasks


# ---------------------------------------------------------------- crash recovery

def _drop_partial_line(path: Path) -> None:
    """Remove a half-written last line (file not ending in a newline)."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        pos = f.seek(0, os.SEEK_END)
        while pos > 0:
            step = min(65536, pos)
            pos -= step
            f.seek(pos)
            chunk = f.read(step)
            i = chunk.rfind(b"\n")
            if i >= 0:
                f.truncate(pos + i + 1)
                return
        f.truncate(0)


def _reverse_lines(f):
    """Yield (start_offset, line_bytes) from the end of a binary file backwards."""
    end = f.seek(0, os.SEEK_END)
    pos, buf = end, b""
    while True:
        step = min(65536, pos)
        pos -= step
        f.seek(pos)
        buf = f.read(step) + buf
        lines = buf.split(b"\n")
        cur_end = pos + len(buf)
        for line in reversed(lines[1:]):
            start = cur_end - len(line)
            yield start, line
            cur_end = start - 1
        buf = lines[0]
        if pos == 0:
            yield 0, buf
            return


def _trim_orphan_tail(path: Path, column: str, valid: set) -> int:
    """Rows at the end of `path` whose `column` is not in `valid` belong to unfinished runs: cut them off."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    if column not in header:
        return 0
    idx, cut, n = header.index(column), None, 0
    with open(path, "rb") as f:
        for start, line in _reverse_lines(f):
            if start == 0:
                break
            if not line:
                continue
            row = next(csv.reader([line.decode()]))
            if len(row) > idx and row[idx] in valid:
                break
            cut, n = start, n + 1
    if cut is not None:
        with open(path, "rb+") as f:
            f.truncate(cut)
    return n


def repair(out: Path) -> None:
    for name in ["initial_boards", "runs", "run_objects", "object_instances"]:
        _drop_partial_line(out / f"{name}.csv")
    run_ids = {r["run_id"] for r in read_rows(out / "runs.csv")}
    board_ids = {r["board_id"] for r in read_rows(out / "runs.csv")}
    dropped = _trim_orphan_tail(out / "run_objects.csv", "run_id", run_ids)
    dropped += _trim_orphan_tail(out / "object_instances.csv", "run_id", run_ids)
    dropped += _trim_orphan_tail(out / "initial_boards.csv", "board_id", board_ids)
    if dropped:
        print(f"  repaired: removed {dropped} rows of unfinished runs")


# ---------------------------------------------------------------- lock

class _Lock:
    """Stops two processes writing the same batch folder at once."""

    def __init__(self, out: Path):
        self.path = out / ".lock"

    def __enter__(self):
        if self.path.exists():
            try:
                pid = int(self.path.read_text().strip() or 0)
                os.kill(pid, 0)
                raise RuntimeError(f"{self.path.parent} is already being written by process {pid}")
            except (ProcessLookupError, ValueError):
                self.path.unlink()          # stale lock from a crashed run
            except PermissionError:
                raise RuntimeError(f"{self.path.parent} is locked by another user's process")
        self.path.write_text(str(os.getpid()))
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------- main

def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _allocation_info(batch, per_density, done) -> dict:
    if batch.random_mode:
        per_size = {}
        for (s, d), n in done.items():
            if _in_range(batch, s, d):
                per_size[s] = per_size.get(s, 0) + n
        total = sum(per_size.values())
        return {
            "mode": "random",
            "size_range": batch.size_range,
            "density_range": batch.density_range,
            "requested_total_runs": batch.total_runs,
            "planned_total_runs": batch.total_runs,
            "done_total_runs": total,
            "done_per_size": {str(s): per_size[s] for s in sorted(per_size)},
        }
    nd = len(batch.densities)
    rows = []
    for s in batch.sizes:
        rows.append({
            "size": s,
            "weight": round(s ** batch.size_weight, 6),
            "runs_per_density": per_density[s],
            "runs_total": per_density[s] * nd,
            "done_per_density": {str(d): done.get((s, d), 0) for d in batch.densities},
            "done_total": sum(done.get((s, d), 0) for d in batch.densities),
        })
    return {
        "mode": "grid",
        "requested_total_runs": batch.total_runs,
        "planned_total_runs": sum(r["runs_total"] for r in rows),
        "done_total_runs": sum(r["done_total"] for r in rows),
        "sizes": rows,
    }


def run_batch(cfg: RunConfig, batch: BatchConfig, limit: int | None = None, verbose: bool = True) -> None:
    out = batch.path
    out.mkdir(parents=True, exist_ok=True)
    with _Lock(out):
        _run_batch(cfg, batch, out, limit, verbose)


def _run_batch(cfg, batch, out, limit, verbose):
    repair(out)
    (out / "STOP").unlink(missing_ok=True)
    done, max_seed, run_ids, board_ids = scan_existing(out, cfg.config_id)
    if batch.random_mode:
        per_density = None
        tasks = plan_random(cfg, batch, done, max_seed)
    else:
        per_density = allocate(batch)
        tasks = plan_tasks(cfg, batch, per_density, done, max_seed)
    if limit:
        tasks = tasks[:limit]

    meta_path = out / f"config_{cfg.config_id}.json"
    meta = {"code_version": __version__, "config_id": cfg.config_id, "run_config": cfg.to_dict(),
            "batch": dict(batch.__dict__), "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def save_meta():
        meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        meta["allocation"] = _allocation_info(batch, per_density, done)
        _write_json(meta_path, meta)

    save_meta()
    if verbose:
        a = meta["allocation"]
        print(f"[{batch.name}] config {cfg.config_id}: {a['done_total_runs']}/{a['planned_total_runs']} done, "
              f"{len(tasks)} to run now")
        if batch.random_mode:
            print(f"  random sizes {batch.size_range[0]}..{batch.size_range[1]}, "
                  f"densities {batch.density_range[0]}..{batch.density_range[1]}")
        for r in a.get("sizes", []):
            print(f"  size {r['size']:>4}: {r['runs_per_density']:>7} per density  "
                  f"({r['done_total']}/{r['runs_total']} done)")
    if not tasks:
        return

    catalog = ObjectCatalog()
    catalog.merge_rows(read_rows(out / "objects.csv"))
    tables = {
        "initial_boards": CsvTable(out / "initial_boards.csv", BOARD_FIELDS),
        "run_objects": CsvTable(out / "run_objects.csv", RUN_OBJECT_FIELDS),
        "object_instances": CsvTable(out / "object_instances.csv", INSTANCE_FIELDS),
        "runs": CsvTable(out / "runs.csv", run_fields(cfg)),
    }
    known_boards = {r["board_id"] for r in read_rows(out / "initial_boards.csv")}
    state = {"stop": False, "signals": 0, "n": 0}
    t0 = time.time()

    def on_signal(sig, frame):
        state["signals"] += 1
        if state["signals"] == 1:
            state["stop"] = True
            print("\n  stopping: finishing runs in progress (Ctrl+C again to quit now)", flush=True)
        else:
            raise KeyboardInterrupt

    def stop_requested():
        if (out / "STOP").exists():
            (out / "STOP").unlink(missing_ok=True)
            if not state["stop"]:
                print("  STOP file found: finishing runs in progress", flush=True)
            state["stop"] = True
        return state["stop"]

    def commit(board_row, res):
        # objects + child rows first, runs.csv last: a row in runs.csv means the run is complete
        before = len(catalog)
        catalog.merge_rows(res.object_rows)
        if len(catalog) != before:
            catalog.write(out / "objects.csv")
        if board_row["board_id"] not in known_boards:
            tables["initial_boards"].append(board_row)
            known_boards.add(board_row["board_id"])
        tables["run_objects"].extend(res.run_object_rows)
        tables["object_instances"].extend(res.instance_rows)
        for name in ["initial_boards", "run_objects", "object_instances"]:
            tables[name].flush()
        tables["runs"].append(res.run_row)
        tables["runs"].flush()
        k = _key(res.run_row["size"], res.run_row["density"])
        done[k] = done.get(k, 0) + 1
        state["n"] += 1
        if verbose and (state["n"] % batch.flush_every == 0 or state["n"] == len(tasks)):
            rate = state["n"] / (time.time() - t0)
            left = (len(tasks) - state["n"]) / rate if rate else 0
            print(f"  {state['n']}/{len(tasks)} runs  ({rate:.1f}/s, ~{left / 3600:.1f} h left, "
                  f"{len(catalog)} object types)", flush=True)
        if state["n"] % batch.flush_every == 0:
            save_meta()

    def log_error(task, err):
        with open(out / "errors.log", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} size={task[1]} density={task[2]} seed={task[3]}\n{err}\n")
        print(f"  error on size={task[1]} density={task[2]} seed={task[3]} (see errors.log)", flush=True)

    old_int = signal.signal(signal.SIGINT, on_signal)
    old_term = signal.signal(signal.SIGTERM, on_signal)
    workers = batch.workers or os.cpu_count() or 1
    ex = None
    try:
        if workers == 1:
            for task in tasks:
                if stop_requested():
                    break
                try:
                    board_row, res = _work(task)
                except KeyboardInterrupt:
                    raise
                except Exception:
                    log_error(task, traceback.format_exc())
                    continue
                commit(board_row, res)
        else:
            ex = ProcessPoolExecutor(workers, initializer=_init_worker)
            it, pending = iter(tasks), {}

            def refill():
                while not state["stop"] and len(pending) < workers * 2:
                    task = next(it, None)
                    if task is None:
                        return
                    pending[ex.submit(_work, task)] = task

            refill()
            while pending:
                finished, _ = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                for fut in finished:
                    task = pending.pop(fut)
                    if fut.cancelled():
                        continue
                    try:
                        board_row, res = fut.result()
                    except Exception:
                        log_error(task, traceback.format_exc())
                        continue
                    commit(board_row, res)
                if stop_requested():
                    for fut in list(pending):
                        if fut.cancel():
                            pending.pop(fut)
                else:
                    refill()
            ex.shutdown()
            ex = None
    except KeyboardInterrupt:
        print("  quit now: runs in progress were dropped, saved data is complete", flush=True)
        if ex is not None:
            for p in list(getattr(ex, "_processes", {}).values()):
                p.terminate()
            ex.shutdown(wait=False, cancel_futures=True)
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        for t in tables.values():
            t.close()
        catalog.write(out / "objects.csv")
        save_meta()
        if verbose:
            a = meta["allocation"]
            left = a["planned_total_runs"] - a["done_total_runs"]
            print(f"[{batch.name}] {a['done_total_runs']}/{a['planned_total_runs']} done. "
                  + ("Batch complete." if left <= 0 else "Run the same command again to continue."))
