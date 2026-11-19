import pandas as pd
PATH = "data/massive_random/clean/"

#runs = pd.read_csv(PATH + "runs.csv.gz")
#boards = pd.read_csv(PATH + "initial_boards.csv.gz")
objects = pd.read_csv(PATH + "objects.csv.gz")
#robjs = pd.read_csv(PATH + "run_objects.csv.gz")

"""print(runs.columns)
print(boards.columns)
print(objects.columns)
print(robjs.columns)"""

#objects = objects[objects["kind"] == "ship"]

print(objects["kind"].value_counts())