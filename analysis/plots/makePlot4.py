from plot import *


title = "Size vs Settle Generation"


fig, ax = plt.subplots(figsize=(12, 6))


sns.scatterplot(
    data=runs,
    x="size",
    y="settle_gen",
    s=10,
    alpha=0.7,
    linewidth=0,
    ax=ax,
)


ax.set_xlabel("Size of Board")
ax.set_ylabel("Settle Generation")
ax.set_title(title)


ax.set_xlim(runs["size"].min() - 1, runs["size"].max() + 1)
ax.set_ylim(bottom=0)


fig.tight_layout()
fig.savefig(path / f"{title}.png", dpi=300, bbox_inches="tight")