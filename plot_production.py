"""Create figures and peak tables from the production results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


LATTICE_SIZES = [8, 16, 32]
FIGURE_DIRECTORY = Path("figures")
FIGURE_DIRECTORY.mkdir(exist_ok=True)

QUANTITIES = [
    ("energy_per_site", "Energy per site"),
    ("magnetization_per_site", "Magnetization per site"),
    ("heat_capacity", "Heat capacity"),
    ("susceptibility", "Susceptibility"),
]
DEFECT_TYPES = ["vacancy", "oxygen_attached", "oxygen_substituted"]
EFFICIENCY_CASES = [
    ("pristine", 0.0, "Pristine"),
    ("vacancy", 0.30, "30% Vacancy"),
    ("oxygen_attached", 0.30, "30% Oxygen Attached"),
    ("oxygen_substituted", 0.30, "30% Oxygen Substituted"),
]


def plot_algorithm_comparison(df, lattice_size):
    pristine = df[df["defect_type"] == "pristine"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)

    for ax, (column, label) in zip(axes.flat, QUANTITIES):
        for algorithm, values in pristine.groupby("algorithm"):
            ax.plot(values["temperature"], values[column], marker="o", label=algorithm)
        ax.set_ylabel(label)
        ax.set_xlabel("Reduced temperature")

    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIRECTORY / f"algorithm_comparison_L{lattice_size}.png", dpi=300
    )
    plt.close(fig)


def plot_defect_comparison(df, lattice_size):
    averaged = (
        df.groupby(
            ["defect_type", "defect_concentration", "temperature"],
            as_index=False,
        )[["magnetization_per_site", "susceptibility"]]
        .mean()
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)

    for column_index, defect_type in enumerate(DEFECT_TYPES):
        values = averaged[averaged["defect_type"] == defect_type]

        for concentration, group in values.groupby("defect_concentration"):
            label = f"{concentration:.0%}"
            axes[0, column_index].plot(
                group["temperature"],
                group["magnetization_per_site"],
                marker="o",
                label=label,
            )
            axes[1, column_index].plot(
                group["temperature"], group["susceptibility"], marker="o", label=label
            )

        axes[0, column_index].set_title(defect_type.replace("_", " ").title())
        axes[0, column_index].set_ylabel("Magnetization per site")
        axes[1, column_index].set_ylabel("Susceptibility")
        axes[1, column_index].set_xlabel("Reduced temperature")
        axes[0, column_index].legend(title="Defects")

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIRECTORY / f"defect_comparison_L{lattice_size}.png", dpi=300
    )
    plt.close(fig)


def plot_algorithm_efficiency(df, lattice_size):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True)

    for column_index, (defect_type, concentration, title) in enumerate(
        EFFICIENCY_CASES
    ):
        values = df[
            (df["defect_type"] == defect_type)
            & (df["defect_concentration"] == concentration)
        ]

        for algorithm, group in values.groupby("algorithm"):
            axes[0, column_index].plot(
                group["temperature"],
                group["energy_autocorrelation"],
                marker="o",
                label=algorithm,
            )
            axes[1, column_index].plot(
                group["temperature"],
                group["independent_samples_per_second"],
                marker="o",
                label=algorithm,
            )

        axes[0, column_index].set_title(title)
        axes[0, column_index].set_ylabel("Energy autocorrelation")
        axes[1, column_index].set_ylabel("Independent samples per second")
        axes[1, column_index].set_xlabel("Reduced temperature")
        axes[1, column_index].set_yscale("log")

    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIRECTORY / f"algorithm_efficiency_L{lattice_size}.png", dpi=300
    )
    plt.close(fig)


def make_peak_table(df, lattice_size):
    minimum_temperature = df["temperature"].min()
    maximum_temperature = df["temperature"].max()

    def boundary_label(temperature):
        if temperature == minimum_temperature:
            return "lower"
        if temperature == maximum_temperature:
            return "upper"
        return "interior"

    rows = []
    groups = df.groupby(["defect_type", "defect_concentration", "algorithm"])
    for (defect_type, concentration, algorithm), values in groups:
        susceptibility_peak = values.loc[
            values["susceptibility"].idxmax(), "temperature"
        ]
        heat_capacity_peak = values.loc[
            values["heat_capacity"].idxmax(), "temperature"
        ]
        rows.append(
            {
                "lattice_size": lattice_size,
                "defect_type": defect_type,
                "defect_concentration": concentration,
                "algorithm": algorithm,
                "susceptibility_peak_temperature": susceptibility_peak,
                "heat_capacity_peak_temperature": heat_capacity_peak,
                "susceptibility_peak_boundary": boundary_label(susceptibility_peak),
                "heat_capacity_peak_boundary": boundary_label(heat_capacity_peak),
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(f"results/peak_temperatures_L{lattice_size}.csv", index=False)
    return table


data = {}
peak_tables = []
for lattice_size in LATTICE_SIZES:
    df = pd.read_csv(f"results/production_L{lattice_size}.csv")
    data[lattice_size] = df
    plot_algorithm_comparison(df, lattice_size)
    plot_defect_comparison(df, lattice_size)
    plot_algorithm_efficiency(df, lattice_size)
    peak_tables.append(make_peak_table(df, lattice_size))

pd.concat(peak_tables, ignore_index=True).to_csv(
    "results/peak_temperatures_all.csv", index=False
)


# Compare L=8 and L=16 for representative defect cases.
size_cases = [
    ("pristine", 0.0, "Pristine"),
    ("vacancy", 0.10, "10% Vacancy"),
    ("oxygen_attached", 0.10, "10% Oxygen Attached"),
    ("oxygen_substituted", 0.10, "10% Oxygen Substituted"),
]
fig, axes = plt.subplots(2, 4, figsize=(16, 6), sharex=True)

for column_index, (defect_type, concentration, title) in enumerate(size_cases):
    for lattice_size, df in data.items():
        values = df[
            (df["defect_type"] == defect_type)
            & (df["defect_concentration"] == concentration)
        ]
        values = values.groupby("temperature", as_index=False)[
            ["magnetization_per_site", "susceptibility"]
        ].mean()

        axes[0, column_index].plot(
            values["temperature"],
            values["magnetization_per_site"],
            marker="o",
            label=f"L={lattice_size}",
        )
        axes[1, column_index].plot(
            values["temperature"],
            values["susceptibility"],
            marker="o",
            label=f"L={lattice_size}",
        )

    axes[0, column_index].set_title(title)
    axes[0, column_index].set_ylabel("Magnetization per site")
    axes[1, column_index].set_ylabel("Susceptibility")
    axes[1, column_index].set_xlabel("Reduced temperature")
    axes[1, column_index].set_xticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])

axes[0, 0].legend()
fig.tight_layout()
fig.savefig(FIGURE_DIRECTORY / "finite_size_comparison.png", dpi=300)
plt.close(fig)

print("Production figures and peak-temperature tables created")
