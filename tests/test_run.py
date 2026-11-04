import numpy as np
import pytest

from gol import Board, InitialBoard, Run, RunConfig
from gol.life import parse_rle
from gol.names import name_for

GLIDER = parse_rle("bo$2bo$3o!")          # moves (+1, +1)
BLOCK = parse_rle("2o$2o!")


def place(n, *items):
    a = np.zeros((n, n), np.uint8)
    for pat, r, c in items:
        a[r:r + pat.shape[0], c:c + pat.shape[1]] |= pat
    return a


def counts(res):
    return {(name_for(r["apgcode"]) or r["apgcode"], r["fate"]): r["count"] for r in res.run_object_rows}


def test_r_pentomino():
    res = Run(InitialBoard.from_pattern(parse_rle("b2o$2o$bo!"))).run()
    row = res.run_row
    assert row["end_type"] == "oscillating+ships"
    assert row["num_objects"] == 25 and row["num_escaped"] == 6
    assert 1095 <= row["settle_gen"] <= 1110
    c = counts(res)
    assert c[("block", "remained")] == 8 and c[("glider", "escaped")] == 6
    assert c[("beehive", "remained")] == 4 and c[("blinker", "remained")] == 4


def test_lone_glider_escapes():
    res = Run(InitialBoard.from_pattern(GLIDER)).run()
    assert res.run_row["end_type"] == "ships_only"
    assert res.run_row["settle_gen"] == 0 and res.run_row["num_escaped"] == 1


def test_block_only():
    res = Run(InitialBoard.from_pattern(BLOCK)).run()
    assert res.run_row["end_type"] == "still" and res.run_row["board_period"] == 1


def test_extinct():
    res = Run(InitialBoard.from_pattern(parse_rle("2o!"))).run()
    assert res.run_row["end_type"] == "extinct" and res.run_row["num_objects"] == 0


def test_glider_hits_block_is_reinserted():
    cells = place(24, (GLIDER, 0, 0), (BLOCK, 14, 14))
    r = Run(InitialBoard.from_pattern(cells))
    res = r.run()
    glider = [i for i in r.instances if i.apgcode == "xq4_153"][0]
    assert glider.release_gen is not None      # it was taken off the board...
    assert glider.reinserted >= 1              # ...and put back before it reached the block
    assert glider.fate == "destroyed"
    assert res.run_row["num_ship_crashes"] == 1


def test_two_gliders_head_on():
    cells = place(30, (GLIDER, 0, 0), (np.rot90(GLIDER, 2), 22, 22))
    r = Run(InitialBoard.from_pattern(cells))
    r.run()
    gl = [i for i in r.instances if i.apgcode == "xq4_153" and i.first_seen_gen == 0]
    assert len(gl) == 2 and all(i.reinserted >= 1 for i in gl)


def brute_force(cells, gens):
    b = Board(cells, border_ratio=2, max_border_ratio=10_000)
    for _ in range(gens):
        b.ensure_margin()
        b.step()
    return b


def cellset(board, extra_remove=()):
    xs, ys, *_ = board.live_cells()
    s = set(zip(xs.tolist(), ys.tolist()))
    for x, y in extra_remove:
        s.discard((x, y))
    return s


@pytest.mark.parametrize("size,density,seed", [(16, 0.5, s) for s in range(6)] + [(32, 0.35, s) for s in range(3)])
def test_ghosts_are_exact(size, density, seed):
    """Run with ghosts == plain simulation with escaped ships subtracted."""
    r = Run(InitialBoard(size, density, seed))
    res = r.run()
    brute = brute_force(r.initial.cells, r.gen)
    ghost_cells = [tuple(p) for g in r.ghosts for p in g.cells_at(r.gen).tolist()]
    assert cellset(r.board) == cellset(brute, ghost_cells)
    assert set(map(tuple, ghost_cells)) <= cellset(brute)       # ghosts are where the real ships are
    assert res.run_row["periodic_check_failures"] == 0


def test_board_grows():
    b = Board(GLIDER, border_ratio=1, growth_factor=2, edge_margin=4)
    start = b.side
    for _ in range(400):
        b.ensure_margin()
        b.step()
    assert b.population() == 5 and b.side > start and b.expansions > 0


def test_pseudo_objects_are_split():
    # two blinkers two cells apart (merged by merge_dist=2) -> counted as 2 blinkers
    cells = place(12, (parse_rle("3o!"), 2, 0), (parse_rle("3o!"), 2, 5))
    res = Run(InitialBoard.from_pattern(cells)).run()
    assert counts(res) == {("blinker", "remained"): 2}
    # a beacon (two blocks touching at a corner) is a real object and must not be split
    res = Run(InitialBoard.from_pattern(parse_rle("2o$2o$2b2o$2b2o!"))).run()
    assert counts(res) == {("beacon", "remained"): 1}
