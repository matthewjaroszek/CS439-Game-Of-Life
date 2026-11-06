import pandas as pd

runs = pd.read_csv("analysis/runs.csv")
pd.set_option('display.multi_sparse', False)

print(runs.value_counts(['settle_type', 'has_still', 'has_osc', 'has_ship']))