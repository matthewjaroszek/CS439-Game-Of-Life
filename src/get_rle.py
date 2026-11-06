import pandas as pd
from urllib.parse import quote
from gol.initial_board import InitialBoard
from gol.life import to_rle

data = "massive"
board_id = "b9cb9ae4fb0d7683"
site = "https://simulate-game-of-life.pages.dev/"

runs = pd.read_csv(f"data/{data}/runs.csv")
boards = pd.read_csv(f"data/{data}/initial_boards.csv").set_index("board_id")

matches = runs[runs["board_id"] == board_id]
if matches.empty:
    raise SystemExit(f"board {board_id} not found in data/{data}/runs.csv")
r = matches.iloc[0]          # one board can have several runs if you changed run settings
b = boards.loc[board_id]

cells = InitialBoard.decode_cells(b["cells_b64"], int(b["size"]))
rle = to_rle(cells)

print(r["size"], r["density"], r["seed"], r["end_type"], r["settle_gen"])
print(rle)
print(f"{site}/#rle={quote(rle)}")