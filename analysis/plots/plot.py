import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns
import numpy as np

runs = pd.read_csv("analysis/runs.csv")
path = Path("analysis/plots/graphs")
path.mkdir(parents=True, exist_ok=True)

# Shared category order and colors for every plot.
settle_types = sorted(runs["settle_type"].dropna().unique())

palette = [
    "#E6194B",  # Red
    #"#F032E6",   # Magenta 
    "#4363D8",  # Blue
    "#3CB44B",  # Green
    #"#FFE119",   # Yellow
    "#F58231",  # Orange
    "#911EB4",  # Purple
    "#42D4F4",  # Cyan
    #"#808080",   # Gray
]

settle_colors = dict(zip(settle_types, palette))
print(settle_colors)
print(settle_types)