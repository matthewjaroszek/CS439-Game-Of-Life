"""Run a batch of random soups and write CSVs.

    python scripts/run_batch.py --config configs/default.yaml
    python scripts/run_batch.py --config configs/quick.yaml --workers 1
total_runs is a target for the folder: re-running the same command resumes, raising it adds more.
Stop any time with Ctrl+C (finishes runs in progress; twice = quit now) or by creating data/<name>/STOP.
"""
import argparse
import dataclasses

import scripts._path as _path  # noqa: F401
from gol.batch import run_batch
from gol.config import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--name", help="override batch name (output folder)")
    ap.add_argument("--workers", type=int, help="override number of worker processes")
    ap.add_argument("--total-runs", type=int, help="override total_runs (the target for the folder)")
    ap.add_argument("--limit", type=int, help="only do the next N pending runs this time")
    args = ap.parse_args()
    cfg, batch = load_config(args.config)
    if args.name:
        batch = dataclasses.replace(batch, name=args.name)
    if args.workers is not None:
        batch = dataclasses.replace(batch, workers=args.workers)
    if args.total_runs is not None:
        batch = dataclasses.replace(batch, total_runs=args.total_runs)
    run_batch(cfg, batch, limit=args.limit)


if __name__ == "__main__":
    main()
