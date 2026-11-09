import pandas as pd
from urllib.parse import quote
from gol.initial_board import InitialBoard
from gol.life import to_rle


data = "massive_random"
x = 21
colname = "end_type"
expected_value = "timeout"

site = "https://10390007.simulate-game-of-life.pages.dev"

runs = pd.read_csv(f"data/{data}/clean_runs.gz")
boards = pd.read_csv(f"data/{data}/clean_initial_boards.gz")

matches = runs.loc[runs[colname] == expected_value]

if not 1 <= x <= len(matches):
    raise SystemExit(
        f"Found {len(matches)} rows where {colname} == {expected_value!r}; "
        f"x must be between 1 and {len(matches)}."
    )

r = matches.iloc[x - 1]
board_id = r["board_id"]

board_matches = boards.loc[boards["board_id"] == board_id]

if board_matches.empty:
    raise SystemExit(
        f"Board {board_id} not found in data/{data}/initial_boards.csv.gz"
    )

b = board_matches.iloc[0]

cells = InitialBoard.decode_cells(b["cells_b64"], int(b["size"]))
rle = to_rle(cells)

print(f"Match {x} of {len(matches)} | board_id: {board_id}")
print(r["size"], r["density"], r["seed"], r["end_type"], r["settle_gen"])
print(rle)
print(f"{site.rstrip('/')}/#rle={quote(rle, safe='')}")