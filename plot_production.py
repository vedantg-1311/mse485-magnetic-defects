"""Create figures from the completed L=8 production results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTS_FILE = "results/production_L8.csv"
FIGURE_DIRECTORY = Path("figures")

df = pd.read_csv(RESULTS_FILE)
FIGURE_DIRECTORY.mkdir(exist_ok=True)


# Compare the three algorithms for the pristine lattice.
pristine = df[df["defect_type"] == "pristine"]
quantities = [
    ("energy_per_site", "Energy per site"),
    ("magnetization_per_site", "Magnetization per site"),
    ("heat_capacity", "Heat capacity"),
    ("susceptibility", "Susceptibility"),
]

fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
for ax, (column, label) in zip(axes.flat, quantities):
    for algorithm, values in pristine.groupby("algorithm"):
        ax.plot(values["temperature"], values[column], marker="o", label=algorithm)
    ax.set_ylabel(label)
    ax.set_xlabel("Reduced temperature")

axes[0, 0].legend()
fig.tight_layout()
fig.savefig(FIGURE_DIRECTORY / "algorithm_comparison_L8.png", dpi=300)
plt.close(fig)


# Show defect trends using the mean result from the three algorithms.
averaged = (
    df.groupby(["defect_type", "defect_concentration", "temperature"], as_index=False)
    [["magnetization_per_site", "susceptibility"]]
    .mean()
)
defect_types = ["vacancy", "oxygen_attached", "oxygen_substituted"]

fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
for column_index, defect_type in enumerate(defect_types):
    values = averaged[averaged["defect_type"] == defect_type]

    for concentration, group in values.groupby("defect_concentration"):
        label = f"{concentration:.0%}"
        axes[0, column_index].plot(
            group["temperature"], group["magnetization_per_site"], marker="o", label=label
        )
        axes[1, column_index].plot(
            group["temperature"], group["susceptibility"], marker="o", label=label
        )

    title = defect_type.replace("_", " ").title()
    axes[0, column_index].set_title(title)
    axes[0, column_index].set_ylabel("Magnetization per site")
    axes[1, column_index].set_ylabel("Susceptibility")
    axes[1, column_index].set_xlabel("Reduced temperature")
    axes[0, column_index].legend(title="Defects")

fig.tight_layout()
fig.savefig(FIGURE_DIRECTORY / "defect_comparison_L8.png", dpi=300)
plt.close(fig)

print("Figures saved in the figures directory")
