"""Swendsen-Wang cluster updates for the diluted Ising model."""

import numpy as np

from wolff import bond_probability


def find_cluster(parent, site):
    """Return the root of the cluster containing a site."""
    while parent[site] != site:
        parent[site] = parent[parent[site]]
        site = parent[site]
    return site


def join_clusters(parent, site_a, site_b):
    """Join the clusters containing two sites."""
    root_a = find_cluster(parent, site_a)
    root_b = find_cluster(parent, site_b)

    if root_a != root_b:
        parent[root_b] = root_a


def swendsen_wang_update(
    spins, occupied, neighbors, couplings, temperature, rng
):
    """Build all clusters and independently flip each with probability one-half."""
    parent = np.arange(len(spins))

    for site in range(len(spins)):
        if not occupied[site]:
            continue

        for neighbor_index, neighbor in enumerate(neighbors[site]):
            if neighbor < 0 or neighbor <= site:
                continue

            if not occupied[neighbor] or spins[neighbor] != spins[site]:
                continue

            probability = bond_probability(
                couplings[site, neighbor_index], temperature
            )

            if rng.random() < probability:
                join_clusters(parent, site, neighbor)

    clusters = {}
    for site in np.flatnonzero(occupied):
        root = find_cluster(parent, site)
        clusters.setdefault(root, []).append(site)

    flipped_spins = 0
    for cluster in clusters.values():
        if rng.random() < 0.5:
            spins[cluster] *= -1
            flipped_spins += len(cluster)

    return flipped_spins, len(clusters)
