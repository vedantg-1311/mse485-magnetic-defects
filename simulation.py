"""Run Monte Carlo simulations and collect measurements."""

from time import perf_counter

import numpy as np

from metropolis import metropolis_sweep
from observables import total_energy, total_magnetization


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
