import pandas as pd

df = pd.read_csv("analysis/runs.csv")
pd.set_option('display.multi_sparse', False)

runs = pd.read_csv("data/massive/runs.csv")
iboards = pd.read_csv("data/massive/initial_boards.csv")
objects = pd.read_csv("data/massive/objects.csv")
ro = pd.read_csv("data/massive/run_objects.csv")
print("\nruns.csv", runs.columns)
print("\ninitial_boards.csv", iboards.columns)
print("\nrun_objects.csv", ro.columns)
print("\nobjects.csv", objects.columns)

print("\nCleaned Data CSV\n", df.columns)
print(df.head())
print(df.shape, "\n")

print("\n", )