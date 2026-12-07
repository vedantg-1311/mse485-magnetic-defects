"""Wolff cluster updates for the diluted Ising model."""

import numpy as np


def bond_probability(coupling, temperature):
    """Return the probability of joining an aligned neighboring spin."""
    return 1.0 - np.exp(-2.0 * coupling / temperature)


def wolff_update(spins, occupied, neighbors, couplings, temperature, rng):
    """Build and flip one Wolff cluster."""
    occupied_indices = np.flatnonzero(occupied)
    seed = rng.choice(occupied_indices)

    in_cluster = np.zeros(len(spins), dtype=bool)
    in_cluster[seed] = True
    stack = [seed]

    while stack:
        site = stack.pop()

        for neighbor_index, neighbor in enumerate(neighbors[site]):
            if neighbor < 0:
                continue

            if not occupied[neighbor] or in_cluster[neighbor]:
                continue

            if spins[neighbor] != spins[site]:
                continue

            probability = bond_probability(
                couplings[site, neighbor_index], temperature
            )

            if rng.random() < probability:
                in_cluster[neighbor] = True
                stack.append(neighbor)

    spins[in_cluster] *= -1
    return np.sum(in_cluster)


def wolff_sweep(spins, occupied, neighbors, couplings, temperature, rng):
    """Flip clusters until at least one spin per occupied site is updated."""
    number_occupied = np.sum(occupied)
    flipped_spins = 0
    number_clusters = 0

    while flipped_spins < number_occupied:
        flipped_spins += wolff_update(
            spins, occupied, neighbors, couplings, temperature, rng
        )
        number_clusters += 1

    return flipped_spins, number_clusters
