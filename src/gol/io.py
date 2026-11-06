"""CSV writing/reading helpers and a loader for analysis."""
from __future__ import annotations
import csv
from pathlib import Path


class CsvTable:
    """Append-only CSV with a fixed header. Opening is lazy; the header is written once."""

    def __init__(self, path, fields):
        self.path = Path(path)
        self.fields = fields
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size == 0
        if not new:
            with open(self.path, newline="") as f:
                header = next(csv.reader(f), [])
            if header != list(fields):
                raise ValueError(
                    f"{self.path} has different columns than this config writes (e.g. record_pops changed). "
                    f"Use a new batch name for this config.")
        self._f = open(self.path, "a", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=fields, extrasaction="raise", lineterminator="\n")
        if new:
            self._w.writeheader()

    def append(self, row: dict) -> None:
        self._w.writerow({k: ("" if v is None else v) for k, v in row.items()})

    def extend(self, rows) -> None:
        for r in rows:
            self.append(r)

    def flush(self) -> None:
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_column(path, column) -> set:
    return {r[column] for r in read_rows(path)}


def write_table(path, fields, rows) -> None:
    """Rewrite a whole CSV (used for objects.csv, which is a de-duplicated dimension table)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    tmp.replace(path)


def load_batch(path):
    """Load one batch folder (or the parent data/ folder: all batches are concatenated) into pandas DataFrames.
    Returns dict with keys: objects, initial_boards, runs, run_objects, object_instances."""
    import pandas as pd
    path = Path(path)
    folders = [path] if (path / "runs.csv").exists() else sorted(p for p in path.iterdir() if (p / "runs.csv").exists())
    out = {}
    for name in ["objects", "initial_boards", "runs", "run_objects", "object_instances"]:
        frames = [pd.read_csv(f / f"{name}.csv") for f in folders if (f / f"{name}.csv").exists()]
        if frames:
            df = pd.concat(frames, ignore_index=True)
            key = {"objects": ["apgcode"], "initial_boards": ["board_id"], "runs": ["run_id"]}.get(name)
            out[name] = df.drop_duplicates(subset=key) if key else df
    return out
