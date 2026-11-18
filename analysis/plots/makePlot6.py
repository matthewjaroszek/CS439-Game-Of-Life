from plot import *
from matplotlib.colors import LogNorm


title = "Median Settle Generation by Size and Density"


size_bins = 12
density_bins = 16
min_count = 10      # cells with fewer runs than this are greyed out


data = runs[["size", "density", "settle_gen"]].dropna().copy()

data["size_bin"] = pd.cut(data["size"], size_bins, include_lowest=True)
data["density_bin"] = pd.cut(data["density"], density_bins, include_lowest=True)


grouped = data.groupby(["size_bin", "density_bin"], observed=False)["settle_gen"]

medians = grouped.median().unstack()
counts = grouped.size().unstack()
medians = medians.where(counts >= min_count)


size_labels = [f"{b.left:.0f}–{b.right:.0f}" for b in medians.index]
density_labels = [f"{b.left:.2f}–{b.right:.2f}" for b in medians.columns]

grid = np.ma.masked_invalid(medians.to_numpy(dtype=float))



fig, ax = plt.subplots(figsize=(12, 6))


cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("lightgray")

image = ax.imshow(
    grid,
    origin="lower",
    aspect="auto",
    cmap=cmap,
    norm=LogNorm(vmin=max(1, grid.min()), vmax=grid.max()),
)


for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        if not np.ma.is_masked(grid[i, j]):
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white")


colorbar = fig.colorbar(image, ax=ax)
colorbar.set_label("Median Settle Generation (log scale)")



ax.set_xticks(range(len(density_labels)))
ax.set_xticklabels(density_labels, rotation=45, ha="right")
ax.set_yticks(range(len(size_labels)))
ax.set_yticklabels(size_labels)

ax.set_xlabel("Initial Density")
ax.set_ylabel("Size of Board")
ax.set_title(title)



path.mkdir(parents=True, exist_ok=True)


fig.tight_layout()
fig.savefig(path / f"{title}.png", dpi=300, bbox_inches="tight")