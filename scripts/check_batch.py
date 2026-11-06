"""Sanity-check a batch folder: row counts, foreign keys, end types, most common objects.

    python scripts/check_batch.py data/default
"""
import sys

import scripts._path as _path  # noqa: F401
from gol.io import load_batch


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/default"
    d = load_batch(path)
    for k, df in d.items():
        print(f"{k:>17}: {len(df):>8} rows")
    runs, ro, obj, ib = d["runs"], d["run_objects"], d["objects"], d["initial_boards"]
    problems = []
    if not runs["board_id"].isin(ib["board_id"]).all():
        problems.append("runs.board_id not all in initial_boards")
    if not ro["run_id"].isin(runs["run_id"]).all():
        problems.append("run_objects.run_id not all in runs")
    if not ro["apgcode"].isin(obj["apgcode"]).all():
        problems.append("run_objects.apgcode not all in objects")
    print("\nIntegrity:", "OK" if not problems else "; ".join(problems))
    retried = int((runs["periodic_check_failures"] > 0).sum())
    if retried:
        print(f"Note: {retried} runs looked periodic once but were not, and kept simulating (not an error)")
    print("\nEnd types:\n" + runs["end_type"].value_counts().to_string())
    top = ro.groupby("apgcode")["count"].sum().sort_values(ascending=False).head(15)
    names = obj.set_index("apgcode")["name"]
    print("\nMost common objects:")
    for code, n in top.items():
        nm = names.get(code)
        print(f"  {n:>8}  {code:<24} {'' if nm != nm or nm is None else nm}")


if __name__ == "__main__":
    main()
