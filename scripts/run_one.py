r"""Run one board and print what happened (handy for debugging and for the report).

    python scripts/run_one.py --size 64 --density 0.35 --seed 1
    python scripts/run_one.py --rle "b2o\$2o\$bo!"          # R-pentomino
    python scripts/run_one.py --size 16 --density 0.5 --seed 3 --show
"""
import argparse
from collections import Counter

import numpy as np

import scripts._path as _path  # noqa: F401
from gol import InitialBoard, Run, RunConfig
from gol.config import load_config
from gol.life import parse_rle
from gol.names import name_for


def ascii_board(board, max_side=100):
    bb = board.bbox()
    if bb is None:
        return "(empty)"
    x0, x1, y0, y1 = bb
    if x1 - x0 > max_side or y1 - y0 > max_side:
        return f"(board is {x1 - x0 + 1}x{y1 - y0 + 1}, too big to print)"
    reg = board.region(x0, x1, y0, y1)
    return "\n".join("".join("#" if v else "." for v in row) for row in reg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML config (uses its run: section)")
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--density", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rle", help="run this pattern instead of a random soup")
    ap.add_argument("--show", action="store_true", help="print the start and end boards")
    args = ap.parse_args()

    cfg = load_config(args.config)[0] if args.config else RunConfig()
    ib = InitialBoard.from_pattern(parse_rle(args.rle)) if args.rle else InitialBoard(args.size, args.density, args.seed)
    run = Run(ib, cfg)
    if args.show:
        print("Start:\n" + "\n".join("".join("#" if v else "." for v in row) for row in ib.cells) + "\n")
    res = run.run()
    row = res.run_row
    for k in ["run_id", "board_id", "config_id", "end_type", "settle_gen", "gens_simulated", "board_period",
              "num_objects", "objects_left", "num_escaped", "num_ship_crashes", "init_pop", "final_pop",
              "peak_pop", "peak_gen", "final_border", "num_expansions", "runtime_sec"]:
        print(f"{k:>18}: {row[k]}")
    print("\nObjects:")
    for r in sorted(res.run_object_rows, key=lambda r: -r["count"]):
        print(f"  {r['count']:>4}  {r['fate']:<9} {r['apgcode']:<28} {name_for(r['apgcode']) or ''}")
    fates = Counter(i.fate for i in run.instances)
    print(f"\nInstances tracked: {len(run.instances)}  {dict(fates)}")
    if args.show:
        print("\nEnd (escaped ships not shown):\n" + ascii_board(run.board))


if __name__ == "__main__":
    main()
