# gol-census

CS439 Game of Life project. Simulates random soups (board size + density), segments the board into objects,
names every object with its Catagolue **apgcode**, and writes tidy CSVs for analysis.

- Input: `size`, `density`, `seed`
- Output per run: generations until every object is classified (`settle_gen`), the list of classified objects
  with counts, and the board's ending type (`end_type`)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"        # or: pip install -r requirements.txt
pytest                         # 41 tests, ~10 s
```

## Run

```bash
python scripts/run_batch.py --config configs/quick.yaml       # smoke test, 30 runs
python scripts/run_batch.py --config configs/default.yaml     # main grid: 3 sizes x 6 densities x 20 seeds
python scripts/run_batch.py --config configs/default.yaml --limit 50 --workers 1
python scripts/check_batch.py data/default                    # integrity check + end types + top objects
python scripts/run_one.py --size 32 --density 0.35 --seed 7 --show
python scripts/run_one.py --rle 'b2o$2o$bo!'                  # R-pentomino: settles at 1105, 25 objects, 6 gliders
```

Re-running a batch resumes it: runs whose `run_id` is already in `runs.csv` are skipped. To make more data,
raise `seeds_per_combo` or add sizes/densities; existing runs are kept.

```python
from gol.io import load_batch
d = load_batch("data/default")      # or "data" to load every batch
runs, run_objects = d["runs"], d["run_objects"]
```

## Layout

```
configs/            YAML configs (run: settings + batch: grid)
scripts/            run_batch.py, run_one.py, check_batch.py
src/gol/
  life.py           step function, RLE read/write
  apgcode.py        Catagolue apgcode encoder (canonical over phases + 8 orientations)
  names.py          common names for known apgcodes
  classifier.py     shape -> still / oscillator / ship (+ period, velocity), cached
  board.py          Board: growable universe with a dynamic border
  initial_board.py  InitialBoard: seeded random soup, stored compactly
  objects.py        ObjectType, ObjectInstance, ObjectCatalog
  ghost.py          escaped ships tracked analytically ("ghosts")
  run.py            Run: simulate, segment, classify, track, end type -> RunResult
  batch.py          parallel batch runner with resume
  io.py             CSV helpers, load_batch()
tests/              pytest
data/               output (git-ignored)
notebooks/          your analysis goes here
```

## Output files (`data/<batch name>/`)

| File | One row per | Key columns |
|---|---|---|
| `initial_boards.csv` | starting board | `board_id`, size, density, seed, init_pop, realized_density, `cells_b64` (bit-packed cells) |
| `runs.csv` | run | `run_id`, `board_id`, `config_id`, end_type, settle_gen, board_period, num_objects, num_escaped, num_ship_crashes, populations, border stats, runtime |
| `run_objects.csv` | (run, object type, fate) | `run_id`, `apgcode`, fate, count |
| `object_instances.csv` | individual object | `run_id`, instance_id, apgcode, first_seen_gen, end_gen, x, y, dx, dy, fate, release_gen, reinserted |
| `objects.csv` | object type (catalog) | `apgcode`, name, kind, period, dx, dy, speed, direction, min/max_pop, bbox, rle |
| `config_<id>.json` | config used | every run setting |

Joins: `runs.board_id -> initial_boards`, `run_objects.run_id -> runs`, `run_objects.apgcode -> objects`.
Rebuild a starting board with `InitialBoard.decode_cells(size, cells_b64)` (useful for features from the initial
position). Coordinates are soup coordinates: (0, 0) is the centre of the starting board.

## Definitions

- **apgcode**: Catagolue's ID for an object. `xs<pop>_...` still life, `xp<period>_...` oscillator,
  `xq<period>_...` spaceship. Block = `xs4_33`, blinker = `xp2_7`, glider = `xq4_153`. Look one up at
  `https://catagolue.hatsya.com/object/<apgcode>/b3s23`.
- **Objects**: live cells within `merge_dist` of each other form one piece. A piece made of parts that never
  interact (e.g. the four blinkers of a traffic light) is split into those parts (`split_pseudo`), so counts are
  strict objects. Pieces touching at a corner that do interact (beacon) stay whole.
- **settle_gen**: the latest generation at which a final object first appeared, i.e. when the board stopped
  changing apart from periodic motion. Resolution is `analyze_every` generations.
- **fate**: `remained` (on the board at the end), `escaped` (ship that will never hit anything),
  `destroyed` (object that later got hit or changed).
- **Ghost ships**: a ship far from everything is removed from the grid and moved analytically. Every generation
  its exact cells are checked against the board and other ghosts; if it comes within reach it is put back
  (`reinserted`) and the crash is simulated normally. Tests check this matches brute-force simulation exactly.
- **end_type**: `extinct`, `still`, `oscillating`, `ships_only`, `still+ships`, `oscillating+ships`
  (from what remains and what escaped), or `timeout` (hit `max_gens`), `growth` (hit `max_border_ratio`).
- **Dynamic border**: the universe starts at `size * (1 + 2*border_ratio)` per side and grows by
  `growth_factor` whenever a live cell gets within `edge_margin` of the edge.

## Tuning

All settings are in the `run:` section of the config (defaults in `src/gol/config.py`). `config_id` is a hash
of these settings and is stored on every run, so runs with different settings never mix.

## Limitations

- Periods above `classify_gens` (64) are not detected; such pieces stay "active" until `max_gens`.
- Objects are grouped by distance, so close but separate objects may briefly look like one piece until they settle.
- Run-to-run timings (`runtime_sec`) depend on the machine.

## Websites

- Simulator : matthewjaroszek.com/Simulate-Game-Of-Life
- Dashboard : matthewjaroszek.com/Game-Of-Life-Dashboard
