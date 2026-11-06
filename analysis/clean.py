import pandas as pd

path = "massive"

runs = pd.read_csv(f"data/{path}/runs.csv")
boards = pd.read_csv(f"data/{path}/initial_boards.csv")

df = runs.merge(boards[["board_id", "realized_density"]], on="board_id", validate="one_to_one")

df = df.drop(columns=["board_id", "config_id", "density", "seed", "num_expansions", "gens_simulated", "final_border", "code_version", 
                      "num_ship_crashes", "num_escaped", "periodic_check_failures", "run_id", "pop_10", "pop_50", "pop_100", "pop_200",
                      ])

df = df.rename(columns={"realized_density" : "density", "end_type" : "settle_type", "board_period" : "period",
                        })

df = df.dropna().reset_index(drop=True)

#df.to_csv("analysis/runs.csv", index=False)