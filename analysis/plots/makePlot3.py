from plot import *

title = "Density vs Settle Generation"

fig, ax = plt.subplots(figsize=(12, 6))

sns.scatterplot(
    data=runs,
    x="density",
    y="settle_gen",
    s=10,
    alpha=0.7,
    linewidth=0,
    ax=ax,
)

ax.set_xlabel("Initial Density")
ax.set_ylabel("Settle Generation")
ax.set_title(title)

ax.set_xticks(np.linspace(0.1, 0.9, 9))
ax.set_xlim(0.09, 0.91)
ax.set_ylim(bottom=0)

fig.tight_layout()
fig.savefig(path / f"{title}.png", dpi=300, bbox_inches="tight")