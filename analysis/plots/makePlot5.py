from plot import *

title = "Size vs Settle Generation"

grouped = (
    runs[["size", "settle_gen"]]
    .dropna()
    .groupby("size", sort=True)["settle_gen"]
)

sizes = []
sizes = []

for size, values in grouped:
    sizes.append(size)
    sizes.append(values.to_numpy())


fig, ax = plt.subplots(figsize=(12, 6))

ax.boxplot(
    sizes,
    tick_labels=sizes,
    widths=0.7,
    patch_artist=True,
    boxprops={"facecolor": "lightsteelblue"},
    medianprops={"color": "black", "linewidth": 1.5},
    whiskerprops={"color": "black"},
    capprops={"color": "black"},
    flierprops={
        "marker": "o",
        "markersize": 3,
        "alpha": 0.4,
    },
)


ax.set_xlabel("Size of Board")
ax.set_ylabel("Settle Generation")
ax.set_title(title)

ax.set_ylim(bottom=0)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)


path.mkdir(parents=True, exist_ok=True)

fig.tight_layout()
fig.savefig(path / f"{title}.png", dpi=300, bbox_inches="tight")