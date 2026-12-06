"""Metropolis updates for the diluted Ising model."""

import numpy as np


def energy_change(spins, occupied, neighbors, couplings, site):
    """Calculate the energy change caused by flipping one spin."""
    neighbor_sum = 0.0

    for neighbor_index, neighbor in enumerate(neighbors[site]):
        if neighbor >= 0 and occupied[neighbor]:
            neighbor_sum += couplings[site, neighbor_index] * spins[neighbor]

    return 2.0 * spins[site] * neighbor_sum


def metropolis_update(spins, occupied, neighbors, couplings, temperature, rng):
    """Attempt one spin flip and return True if it is accepted."""
    occupied_sites = np.flatnonzero(occupied)
    site = rng.choice(occupied_sites)
    delta_energy = energy_change(spins, occupied, neighbors, couplings, site)

    if delta_energy <= 0 or rng.random() < np.exp(-delta_energy / temperature):
        spins[site] *= -1
        return True

    return False


def metropolis_sweep(spins, occupied, neighbors, couplings, temperature, rng):
    """Perform one update attempt per occupied site."""
    accepted_moves = 0
    number_occupied = np.sum(occupied)

    for _ in range(number_occupied):
        accepted_moves += metropolis_update(
            spins, occupied, neighbors, couplings, temperature, rng
        )

    return accepted_moves
