import pandas as pd
import matplotlib.pyplot as plt

runs = pd.read_csv("analysis/runs.csv")
path = "analysis/graphs/"

plt.scatter(runs["density"], runs["settle_gen"], s=1)
plt.xlabel("Initial Density")
plt.ylabel("Settle Generation")
plt.title("Initial Density vs Settle Generation")

ships_only = runs[runs["settle_type"] == "ships_only"]
plt.scatter(ships_only["size"], ships_only["density"], s=1)
plt.xlabel("Size of Board")
plt.ylabel("Density")
plt.title("Initial Density vs Settle Generation for Ship Only Settle Types")

counts = runs.groupby(['size', 'settle_type']).size().unstack()
counts.plot(kind='bar', stacked = True)
plt.xlabel('Size of Board')
plt.ylabel('Settle Type')
plt.title('Size of Board vs Settle Type')
plt.legend(title='Settle Type')
plt.tight_layout()

counts = runs.groupby(['settle_type', 'size']).size().unstack()
counts.plot(kind='bar', stacked = True)
plt.xlabel('Settle Type')
plt.ylabel('Size of Board')
plt.title('Settle Type vs Size of Board')
plt.legend(title='Size of Board')
plt.tight_layout()








plt.show()