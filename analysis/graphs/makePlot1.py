from plot import *

import numpy as np
from matplotlib.ticker import PercentFormatter

title = "Density vs Settle Type — Percentage"

bin_edges = np.linspace(0.1, 0.9, 17)  # Keep bin width at 0.05

# Count each settle type in each density bin.
counts = np.array([
    np.histogram(
        runs.loc[runs["settle_type"] == category, "density"],
        bins=bin_edges,
    )[0]
    for category in settle_types
])

# Normalize each bin independently.
totals = counts.sum(axis=0)
percentages = np.divide(
    counts,
    totals,
    out=np.zeros_like(counts, dtype=float),
    where=totals != 0,
) * 100

fig, ax = plt.subplots(figsize=(12, 6))
bottom = np.zeros(len(bin_edges) - 1)

for category, values in zip(settle_types, percentages):
    ax.bar(
        bin_edges[:-1],
        values,
        width=np.diff(bin_edges),
        bottom=bottom,
        align="edge",
        color=settle_colors[category],
        label=category,
        linewidth=0,
    )
    bottom += values

ax.margins(x=0)
ax.set_xticks(np.linspace(0.1, 0.9, 9))
ax.set_xlim(0.1, 0.9)
ax.set_ylim(0, 100)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.set_xlabel("Initial Density")
ax.set_ylabel("Percentage of Runs Within Density Bin")
ax.set_title(title)

handles, labels = ax.get_legend_handles_labels()

ax.legend(
    handles=handles[::-1],
    labels=labels[::-1],
    title="Settle Type",
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
)

fig.tight_layout()
fig.savefig(path / f"{title}.png", dpi=300, bbox_inches="tight")