"""Run production simulations and save each completed result."""

import csv
import sys
from pathlib import Path

import numpy as np

from analysis import (
    autocorrelation_time,
    independent_samples_per_second,
    summarize_measurements,
)
from defects import add_defects, neighbor_J, occupied_sites
from lattice import make_bond_neighbors, make_honeycomb_neighbors
from simulation import (
    run_metropolis_simulation,
    run_swendsen_wang_simulation,
    run_wolff_simulation,
)


LATTICE_SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 8
TEMPERATURES = np.linspace(1.0, 2.0, 21)
EQUILIBRATION_STEPS = 2_000
MEASUREMENT_STEPS = 10_000
SAMPLE_INTERVAL = 10

DEFECT_CASES = [
    ("pristine", 0.0),
    ("vacancy", 0.10),
    ("vacancy", 0.20),
    ("vacancy", 0.30),
    ("oxygen_attached", 0.10),
    ("oxygen_attached", 0.20),
    ("oxygen_attached", 0.30),
    ("oxygen_substituted", 0.10),
    ("oxygen_substituted", 0.20),
    ("oxygen_substituted", 0.30),
]

ALGORITHMS = {
    "Metropolis": run_metropolis_simulation,
    "Wolff": run_wolff_simulation,
    "Swendsen-Wang": run_swendsen_wang_simulation,
}

OUTPUT_FILE = Path(f"results/production_L{LATTICE_SIZE}.csv")

FIELDNAMES = [
    "lattice_size",
    "algorithm",
    "defect_type",
    "defect_concentration",
    "temperature",
    "number_occupied",
    "energy_per_site",
    "magnetization_per_site",
    "heat_capacity",
    "susceptibility",
    "energy_autocorrelation",
    "magnetization_autocorrelation",
    "independent_samples_per_second",
    "runtime",
]


def result_key(algorithm, defect_type, concentration, temperature):
    """Return the values that identify one completed simulation."""
    return (
        algorithm,
        defect_type,
        round(float(concentration), 2),
        round(float(temperature), 3),
    )


def load_completed_runs():
    """Read completed simulation keys so an interrupted run can resume."""
    if not OUTPUT_FILE.exists():
        return set()

    with OUTPUT_FILE.open(newline="") as file:
        rows = csv.DictReader(file)
        return {
            result_key(
                row["algorithm"],
                row["defect_type"],
                row["defect_concentration"],
                row["temperature"],
            )
            for row in rows
        }


def save_result(result):
    """Append one completed simulation to the output file."""
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    write_header = not OUTPUT_FILE.exists()

    with OUTPUT_FILE.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def main():
    base_neighbors = make_honeycomb_neighbors(LATTICE_SIZE, LATTICE_SIZE)
    bond_neighbors, _ = make_bond_neighbors(base_neighbors)
    completed_runs = load_completed_runs()

    total_runs = len(DEFECT_CASES) * len(TEMPERATURES) * len(ALGORITHMS)
    print(f"Running or resuming {total_runs} L={LATTICE_SIZE} simulations")

    for case_index, (defect_type, concentration) in enumerate(DEFECT_CASES):
        neighbors, site_type, bond_type = add_defects(
            base_neighbors,
            bond_neighbors,
            concentration,
            defect_type,
            rng_seed=42 + case_index,
        )
        occupied = occupied_sites(site_type)
        couplings = neighbor_J(
            neighbors, bond_neighbors, site_type, bond_type
        )
        number_occupied = int(np.sum(occupied))

        for temperature_index, temperature in enumerate(TEMPERATURES):
            for algorithm, simulation_function in ALGORITHMS.items():
                key = result_key(
                    algorithm, defect_type, concentration, temperature
                )
                if key in completed_runs:
                    continue

                spins = np.ones(len(neighbors), dtype=int)
                rng = np.random.default_rng(
                    60001 + case_index * 100 + temperature_index
                )

                measurements = simulation_function(
                    spins=spins,
                    occupied=occupied,
                    neighbors=neighbors,
                    couplings=couplings,
                    temperature=temperature,
                    equilibration_sweeps=EQUILIBRATION_STEPS,
                    measurement_sweeps=MEASUREMENT_STEPS,
                    sample_interval=SAMPLE_INTERVAL,
                    rng=rng,
                )

                summary = summarize_measurements(
                    measurements["energies"],
                    measurements["magnetizations"],
                    temperature,
                    number_occupied,
                )
                energy_tau = autocorrelation_time(
                    measurements["energies"]
                )
                magnetization_tau = autocorrelation_time(
                    np.abs(measurements["magnetizations"])
                )

                result = {
                    "lattice_size": LATTICE_SIZE,
                    "algorithm": algorithm,
                    "defect_type": defect_type,
                    "defect_concentration": concentration,
                    "temperature": temperature,
                    "number_occupied": number_occupied,
                    **summary,
                    "energy_autocorrelation": energy_tau,
                    "magnetization_autocorrelation": magnetization_tau,
                    "independent_samples_per_second": (
                        independent_samples_per_second(
                            len(measurements["energies"]),
                            energy_tau,
                            measurements["runtime"],
                        )
                    ),
                    "runtime": measurements["runtime"],
                }
                save_result(result)
                completed_runs.add(key)

                print(
                    f"Completed {algorithm}, {defect_type}, "
                    f"c={concentration:.0%}, T={temperature:.2f} "
                    f"({len(completed_runs)}/{total_runs})"
                )

    print(f"Finished. Results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
