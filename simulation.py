"""Run Monte Carlo simulations and collect measurements."""

from time import perf_counter

import numpy as np

from metropolis import metropolis_sweep
from observables import total_energy, total_magnetization
from swendsen_wang import swendsen_wang_update
from wolff import wolff_sweep


def run_metropolis_simulation(
    spins,
    occupied,
    neighbors,
    couplings,
    temperature,
    equilibration_sweeps,
    measurement_sweeps,
    sample_interval,
    rng,
):
    """Run a Metropolis simulation and return its measurements."""
    energies = []
    magnetizations = []
    accepted_moves = 0

    start_time = perf_counter()

    for _ in range(equilibration_sweeps):
        metropolis_sweep(spins, occupied, neighbors, couplings, temperature, rng)

    for sweep in range(measurement_sweeps):
        accepted_moves += metropolis_sweep(
            spins, occupied, neighbors, couplings, temperature, rng
        )

        if (sweep + 1) % sample_interval == 0:
            energies.append(total_energy(spins, occupied, neighbors, couplings))
            magnetizations.append(total_magnetization(spins, occupied))

    runtime = perf_counter() - start_time

    return {
        "energies": np.array(energies),
        "magnetizations": np.array(magnetizations),
        "accepted_moves": accepted_moves,
        "runtime": runtime,
    }


def run_wolff_simulation(
    spins,
    occupied,
    neighbors,
    couplings,
    temperature,
    equilibration_sweeps,
    measurement_sweeps,
    sample_interval,
    rng,
):
    """Run a Wolff simulation using one cluster update per step."""
    energies = []
    magnetizations = []
    flipped_spins = 0
    number_clusters = 0

    start_time = perf_counter()

    for _ in range(equilibration_sweeps):
        wolff_sweep(spins, occupied, neighbors, couplings, temperature, rng)

    for sweep in range(measurement_sweeps):
        sweep_flips, sweep_clusters = wolff_sweep(
            spins, occupied, neighbors, couplings, temperature, rng
        )
        flipped_spins += sweep_flips
        number_clusters += sweep_clusters

        if (sweep + 1) % sample_interval == 0:
            energies.append(total_energy(spins, occupied, neighbors, couplings))
            magnetizations.append(total_magnetization(spins, occupied))

    runtime = perf_counter() - start_time

    return {
        "energies": np.array(energies),
        "magnetizations": np.array(magnetizations),
        "flipped_spins": flipped_spins,
        "number_clusters": number_clusters,
        "runtime": runtime,
    }


def run_swendsen_wang_simulation(
    spins,
    occupied,
    neighbors,
    couplings,
    temperature,
    equilibration_sweeps,
    measurement_sweeps,
    sample_interval,
    rng,
):
    """Run a Swendsen-Wang simulation and return its measurements."""
    energies = []
    magnetizations = []
    flipped_spins = 0
    number_clusters = 0

    start_time = perf_counter()

    for _ in range(equilibration_sweeps):
        swendsen_wang_update(
            spins, occupied, neighbors, couplings, temperature, rng
        )

    for sweep in range(measurement_sweeps):
        sweep_flips, sweep_clusters = swendsen_wang_update(
            spins, occupied, neighbors, couplings, temperature, rng
        )
        flipped_spins += sweep_flips
        number_clusters += sweep_clusters

        if (sweep + 1) % sample_interval == 0:
            energies.append(total_energy(spins, occupied, neighbors, couplings))
            magnetizations.append(total_magnetization(spins, occupied))

    runtime = perf_counter() - start_time

    return {
        "energies": np.array(energies),
        "magnetizations": np.array(magnetizations),
        "flipped_spins": flipped_spins,
        "number_clusters": number_clusters,
        "runtime": runtime,
    }
