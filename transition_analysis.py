"""Estimate transition temperatures from the production results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures/transition_temperature")
LATTICE_SIZES = (8, 16, 32)


def load_results():
    files = [RESULTS_DIR / f"production_L{size}.csv" for size in LATTICE_SIZES]
    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


def find_peak(group):
    """Find the susceptibility peak using a three-point quadratic fit."""
    group = group.sort_values("temperature")
    temperatures = group["temperature"].to_numpy()
    susceptibility = group["susceptibility"].to_numpy()
    maximum = int(np.argmax(susceptibility))

    if maximum == 0 or maximum == len(temperatures) - 1:
        return temperatures[maximum], "boundary"

    x = temperatures[maximum - 1:maximum + 2]
    y = susceptibility[maximum - 1:maximum + 2]
    a, b, _ = np.polyfit(x, y, 2)
    fitted_peak = -b / (2 * a)

    if a >= 0 or fitted_peak < x[0] or fitted_peak > x[-1]:
        return temperatures[maximum], "grid maximum"

    return fitted_peak, "quadratic fit"


def calculate_peaks(data):
    columns = [
        "defect_type",
        "defect_concentration",
        "algorithm",
        "lattice_size",
    ]
    rows = []

    for values, group in data.groupby(columns):
        peak, method = find_peak(group)
        rows.append(dict(zip(columns, values)) | {
            "peak_temperature": peak,
            "peak_method": method,
        })

    return pd.DataFrame(rows)


def extrapolate_transition_temperatures(peaks):
    columns = ["defect_type", "defect_concentration", "algorithm"]
    rows = []

    for values, group in peaks.groupby(columns):
        group = group.sort_values("lattice_size")
        reliable = group["peak_method"] != "boundary"

        row = dict(zip(columns, values))
        for _, point in group.iterrows():
            row[f"peak_L{int(point['lattice_size'])}"] = point["peak_temperature"]

        if reliable.all() and len(group) == len(LATTICE_SIZES):
            inverse_size = 1.0 / group["lattice_size"].to_numpy()
            slope, intercept = np.polyfit(
                inverse_size, group["peak_temperature"].to_numpy(), 1
            )
            row.update({
                "transition_temperature": intercept,
                "finite_size_slope": slope,
                "status": "extrapolated",
            })
        else:
            row.update({
                "transition_temperature": np.nan,
                "finite_size_slope": np.nan,
                "status": "peak at temperature boundary",
            })

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_algorithms(estimates):
    """Calculate the mean and spread of valid algorithm estimates."""
    rows = []
    columns = ["defect_type", "defect_concentration"]

    for values, group in estimates.groupby(columns):
        valid = group["transition_temperature"].dropna()
        rows.append(dict(zip(columns, values)) | {
            "mean_transition_temperature": valid.mean() if len(valid) == 3 else np.nan,
            "algorithm_standard_deviation": valid.std(ddof=0) if len(valid) == 3 else np.nan,
            "number_of_valid_algorithms": len(valid),
            "status": "reported" if len(valid) == 3 else "not reliably estimated",
        })

    return pd.DataFrame(rows)


def plot_susceptibility_curves(data, peaks):
    """Plot the susceptibility curves used to locate each peak."""
    case_columns = ["defect_type", "defect_concentration"]

    for (defect_type, concentration), case in data.groupby(case_columns):
        figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)

        for axis, lattice_size in zip(axes, LATTICE_SIZES):
            size_data = case[case["lattice_size"] == lattice_size]

            for algorithm, group in size_data.groupby("algorithm"):
                group = group.sort_values("temperature")
                axis.plot(
                    group["temperature"], group["susceptibility"],
                    marker="o", markersize=3, label=algorithm,
                )

                peak = peaks[
                    (peaks["defect_type"] == defect_type)
                    & (peaks["defect_concentration"] == concentration)
                    & (peaks["algorithm"] == algorithm)
                    & (peaks["lattice_size"] == lattice_size)
                ].iloc[0]
                axis.axvline(peak["peak_temperature"], alpha=0.25)

            axis.set_title(f"L = {lattice_size}")
            axis.set_xlabel(r"Reduced temperature $T^*$")
            axis.grid(alpha=0.2)

        title = defect_type.replace("_", " ").title()
        figure.suptitle(f"{title}, concentration = {concentration:.0%}")
        axes[0].set_ylabel("Magnetic susceptibility")
        axes[-1].legend(fontsize=8)
        figure.tight_layout()

        name = f"{defect_type}_{concentration:.0%}".replace("%", "pct")
        figure.savefig(FIGURES_DIR / f"{name}_susceptibility.png", dpi=300)
        plt.close(figure)


def plot_finite_size_results(peaks, estimates):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    case_columns = ["defect_type", "defect_concentration"]
    for (defect_type, concentration), case in peaks.groupby(case_columns):
        figure, axis = plt.subplots(figsize=(5.5, 4))

        for algorithm, group in case.groupby("algorithm"):
            group = group.sort_values("lattice_size")
            inverse_size = 1.0 / group["lattice_size"].to_numpy()
            temperatures = group["peak_temperature"].to_numpy()
            axis.scatter(inverse_size, temperatures, label=algorithm)

            result = estimates[
                (estimates["defect_type"] == defect_type)
                & (estimates["defect_concentration"] == concentration)
                & (estimates["algorithm"] == algorithm)
            ].iloc[0]

            if result["status"] == "extrapolated":
                fit_x = np.linspace(0, inverse_size.max(), 100)
                fit_y = (
                    result["finite_size_slope"] * fit_x
                    + result["transition_temperature"]
                )
                axis.plot(fit_x, fit_y)

        title = defect_type.replace("_", " ").title()
        axis.set_title(f"{title}, concentration = {concentration:.0%}")
        axis.set_xlabel(r"Inverse lattice size $1/L$")
        axis.set_ylabel(r"Susceptibility-peak temperature $T^*_{\mathrm{peak}}(L)$")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.tight_layout()

        name = f"{defect_type}_{concentration:.0%}".replace("%", "pct")
        figure.savefig(FIGURES_DIR / f"{name}_finite_size.png", dpi=300)
        plt.close(figure)


def main():
    data = load_results()
    peaks = calculate_peaks(data)
    estimates = extrapolate_transition_temperatures(peaks)
    summary = summarize_algorithms(estimates)

    peaks.to_csv(RESULTS_DIR / "transition_peaks_by_size.csv", index=False)
    estimates.to_csv(
        RESULTS_DIR / "transition_temperature_estimates.csv", index=False
    )
    summary.to_csv(RESULTS_DIR / "transition_temperature_summary.csv", index=False)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_susceptibility_curves(data, peaks)
    plot_finite_size_results(peaks, estimates)

    print("Saved results/transition_peaks_by_size.csv")
    print("Saved results/transition_temperature_estimates.csv")
    print("Saved results/transition_temperature_summary.csv")
    print("Saved finite-size plots in figures/transition_temperature/")


if __name__ == "__main__":
    main()
