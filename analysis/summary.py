import pandas as pd

runs = pd.read_csv("analysis/runs.csv")
pd.set_option('display.multi_sparse', False)

print(runs[runs["settle_type"] == "growth"])