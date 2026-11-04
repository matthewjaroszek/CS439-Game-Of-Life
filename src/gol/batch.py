"""Run a grid of (size, density, seed) boards in parallel and write all CSVs for one batch."""
from __future__ import annotations
import json
import multiprocessing as mp
import os
import time

from .config import BatchConfig, RunConfig
from .initial_board import InitialBoard, derive_seed, FIELDS as BOARD_FIELDS
from .io import CsvTable, read_column, read_rows
from .objects import ObjectCatalog, INSTANCE_FIELDS
from .run import Run, RUN_FIELDS, RUN_OBJECT_FIELDS
from . import __version__

_classifier = None   # one cache per worker process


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


def plan(batch: BatchConfig):
    for size in batch.sizes:
        for density in batch.densities:
            for i in range(batch.seeds_per_combo):
                yield int(size), float(density), derive_seed(batch.base_seed, int(size), float(density), i)


def run_batch(cfg: RunConfig, batch: BatchConfig, limit: int | None = None, verbose: bool = True) -> None:
    out = batch.path
    out.mkdir(parents=True, exist_ok=True)
    meta = {"code_version": __version__, "config_id": cfg.config_id, "run_config": cfg.to_dict(),
            "batch": batch.__dict__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / f"config_{cfg.config_id}.json").write_text(json.dumps(meta, indent=2))

    done_runs = read_column(out / "runs.csv", "run_id")
    known_boards = read_column(out / "initial_boards.csv", "board_id")
    catalog = ObjectCatalog()
    catalog.merge_rows(read_rows(out / "objects.csv"))

    tasks = []
    for size, density, seed in plan(batch):
        ib = InitialBoard(size, density, seed, cells=None)
        run_id = Run(ib, cfg).run_id
        if run_id not in done_runs:
            tasks.append((cfg.to_dict(), size, density, seed))
    if limit:
        tasks = tasks[:limit]
    if verbose:
        print(f"[{batch.name}] config {cfg.config_id}: {len(tasks)} runs to do, {len(done_runs)} already done")
    if not tasks:
        return

    tables = {
        "initial_boards": CsvTable(out / "initial_boards.csv", BOARD_FIELDS),
        "runs": CsvTable(out / "runs.csv", RUN_FIELDS),
        "run_objects": CsvTable(out / "run_objects.csv", RUN_OBJECT_FIELDS),
        "object_instances": CsvTable(out / "object_instances.csv", INSTANCE_FIELDS),
    }
    workers = batch.workers or os.cpu_count() or 1
    t0 = time.time()
    try:
        if workers == 1:
            results = map(_work, tasks)
            pool = None
        else:
            pool = mp.Pool(workers)
            results = pool.imap_unordered(_work, tasks, chunksize=4)
        for n, (board_row, res) in enumerate(results, 1):
            if board_row["board_id"] not in known_boards:
                tables["initial_boards"].append(board_row)
                known_boards.add(board_row["board_id"])
            tables["runs"].append(res.run_row)
            tables["run_objects"].extend(res.run_object_rows)
            tables["object_instances"].extend(res.instance_rows)
            catalog.merge_rows(res.object_rows)
            if n % batch.flush_every == 0 or n == len(tasks):
                for t in tables.values():
                    t.flush()
                catalog.write(out / "objects.csv")
                if verbose:
                    rate = n / (time.time() - t0)
                    print(f"  {n}/{len(tasks)} runs  ({rate:.1f}/s, {len(catalog)} object types)")
        if pool:
            pool.close()
            pool.join()
    finally:
        for t in tables.values():
            t.close()
        catalog.write(out / "objects.csv")
