"""Measurements used in the Monte Carlo simulations."""

import numpy as np


def total_magnetization(spins, occupied):
    """Return the sum of the spins on occupied sites."""
    return np.sum(spins[occupied])


def magnetization_per_site(spins, occupied):
    """Return the absolute magnetization per occupied site."""
    return np.abs(total_magnetization(spins, occupied)) / np.sum(occupied)


def total_energy(spins, occupied, neighbors, couplings):
    """Return the total nearest-neighbor energy without double-counting bonds."""
    energy = 0.0

    for i in range(len(spins)):
        if not occupied[i]:
            continue

        for neighbor_index, j in enumerate(neighbors[i]):
            if j >= 0 and occupied[j] and j > i:
                energy -= couplings[i, neighbor_index] * spins[i] * spins[j]

    return energy


def energy_per_site(spins, occupied, neighbors, couplings):
    """Return the total energy divided by the number of occupied sites."""
    return total_energy(spins, occupied, neighbors, couplings) / np.sum(occupied)


def heat_capacity(energies, temperature, number_occupied):
    """Return the heat capacity per occupied site from energy fluctuations."""
    mean_energy = np.mean(energies)
    mean_energy_squared = np.mean(np.asarray(energies) ** 2)
    return (mean_energy_squared - mean_energy**2) / (
        number_occupied * temperature**2
    )


def susceptibility(magnetizations, temperature, number_occupied):
    """Return susceptibility per occupied site from magnetization fluctuations."""
    magnetizations = np.asarray(magnetizations)
    mean_magnetization_squared = np.mean(magnetizations**2)
    mean_absolute_magnetization = np.mean(np.abs(magnetizations))
    return (mean_magnetization_squared - mean_absolute_magnetization**2) / (
        number_occupied * temperature
    )
