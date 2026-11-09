import pandas as pd

path = "massive_random"

runs = pd.read_csv(
    f"data/{path}/runs.csv.gz",
    on_bad_lines="warn",)

boards = pd.read_csv(
    f"data/{path}/initial_boards.csv.gz",
    on_bad_lines="warn")

def valid_id(series):
    return series.astype("string").str.fullmatch(r"[0-9a-f]{16}", na=False)

runs_before = len(runs)
boards_before = len(boards)

valid_runs = (
    valid_id(runs["run_id"])
    & valid_id(runs["board_id"])
    & runs["code_version"].notna()
)

runs = runs.loc[valid_runs].copy()

boards["realized_density"] = pd.to_numeric(
    boards["realized_density"],
    errors="coerce",
)

valid_boards = (
    valid_id(boards["board_id"])
    & boards["realized_density"].between(0, 1)
)

boards = boards.loc[valid_boards].copy()

runs.to_csv(f"data/{path}/clean_runs.csv.gz", index=False)
boards.to_csv(f"data/{path}/clean_initial_boards.csv.gz", index=False)