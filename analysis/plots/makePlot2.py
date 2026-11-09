from plot import *

from matplotlib.ticker import PercentFormatter

title = "Size vs Settle Type — Relative Frequency"

counts = (
    runs.groupby(["size", "settle_type"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=settle_types, fill_value=0)
)

percentages = counts.div(counts.sum(axis=1), axis=0) * 100

ax = percentages.plot(
    kind="bar",
    stacked=True,
    width=1.0,
    rot=0,
    figsize=(12, 6),
    color=[settle_colors[category] for category in percentages.columns],
    linewidth=0,
)
fig = ax.figure

ax.set_xlabel("Size of Board")
ax.set_ylabel("Percentage of Runs Within Board Size")
ax.set_title(title)

ax.margins(x=0)
ax.set_xlim(-0.5, len(percentages) - 0.5)
ax.set_ylim(0, 100)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

handles, labels = ax.get_legend_handles_labels()

ax.legend(
    handles=handles[::-1],
    labels=labels[::-1],
    title="Settle Type",
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
)

path.mkdir(parents=True, exist_ok=True)

fig.tight_layout()
fig.savefig(path / f"{title}.png", dpi=300, bbox_inches="tight")