import numpy as np

from gol import InitialBoard, RunConfig
from gol.batch import run_batch
from gol.config import BatchConfig
from gol.io import load_batch, read_rows


def test_initial_board_roundtrip():
    ib = InitialBoard(37, 0.3, 123)
    row = ib.to_row()
    back = InitialBoard.decode_cells(row["cells_b64"], 37)
    assert np.array_equal(back, ib.cells)
    assert InitialBoard(37, 0.3, 123).board_id == ib.board_id
    assert InitialBoard(37, 0.3, 124).board_id != ib.board_id


def test_config_id_changes():
    assert RunConfig().config_id == RunConfig().config_id
    assert RunConfig(max_gens=5).config_id != RunConfig().config_id


def test_batch_and_resume(tmp_path):
    cfg = RunConfig(max_gens=3000)
    batch = BatchConfig(name="t", out_dir=str(tmp_path), sizes=[8], densities=[0.4], seeds_per_combo=6, workers=1)
    run_batch(cfg, batch, verbose=False)
    runs = read_rows(tmp_path / "t" / "runs.csv")
    assert len(runs) == 6
    run_batch(cfg, batch, verbose=False)                      # resume: nothing new
    assert len(read_rows(tmp_path / "t" / "runs.csv")) == 6
    data = load_batch(tmp_path / "t")
    assert set(data) == {"objects", "initial_boards", "runs", "run_objects", "object_instances"}
    assert data["run_objects"]["apgcode"].isin(data["objects"]["apgcode"]).all()
    assert data["runs"]["board_id"].isin(data["initial_boards"]["board_id"]).all()
