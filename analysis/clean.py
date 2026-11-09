import pandas as pd

path = "massive_random"
runs = pd.read_csv(
    f"data/{path}/runs.csv.gz",
    on_bad_lines="warn",)

boards = pd.read_csv(
    f"data/{path}/initial_boards.csv.gz",
    on_bad_lines="warn")

pre = len(runs)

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

print(f"Removed {runs_before - len(runs)} malformed run rows") #about 2k
print(f"Removed {boards_before - len(boards)} malformed board rows") #about 2k

df = runs.merge(boards[["board_id", "realized_density"]], on="board_id", validate="one_to_one")

df = df.drop(columns=["board_id", "config_id", "density", "seed", "num_expansions", "gens_simulated", "final_border", "code_version", 
                      "num_ship_crashes", "num_escaped", "periodic_check_failures", "run_id"])

df = df.rename(columns={"realized_density" : "density", "end_type" : "settle_type", "board_period" : "period"})

df = df.reset_index(drop=True)

df = df[df["settle_type"] != "osci"] # just 1
df = df[df["settle_type"] != "timeout"] # about 2.5k. generally misclassified
df = df[df["settle_type"] != "growth"] # abiout 1.4k. generally misclassified

print(df.columns)
print(df.head())
print(df.shape)

#df.to_csv("analysis/runs.csv", index=False)

post = len(df)
diff = pre - post
print("Rows deleted: ", diff)
print("Percentage deleted: ", round(diff / pre * 100, 4))