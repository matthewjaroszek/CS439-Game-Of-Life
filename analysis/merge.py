import pandas as pd

path = "data/massive_random/clean"
runs = pd.read_csv(
    f"{path}/runs.csv.gz",
    on_bad_lines="warn",)

boards = pd.read_csv(
    f"{path}/initial_boards.csv.gz",
    on_bad_lines="warn")

boards["realized_density"] = pd.to_numeric(
    boards["realized_density"],
    errors="coerce",
)

df = runs.merge(boards[["board_id", "realized_density"]], on="board_id", validate="one_to_one")

df = df.drop(columns=["board_id", "config_id", "density", "seed", "num_expansions", "gens_simulated", "final_border", "code_version", 
                      "num_ship_crashes", "num_escaped", "periodic_check_failures", "run_id"])

df = df.rename(columns={"realized_density" : "density", "end_type" : "settle_type", "board_period" : "period"})

df = df.reset_index(drop=True)


print(df.columns)
print(df.head())
print(df.shape)

df.to_csv("analysis/runs.csv", index=False)