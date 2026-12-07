import numpy as np


def make_honeycomb_neighbors(Nx, Ny):
    # Atom i has 3 neighbors, stored in neighbors[i]
    # Each unit cell has 2 Cr atoms. Cr-I interactions are ignored here.
    n_sites = 2 * Nx * Ny
    neighbors = np.empty((n_sites, 3), dtype=int)

    def site_index(ix, iy, sublattice):
        return ((ix % Nx) * Ny + (iy % Ny)) * 2 + sublattice

    for ix in range(Nx):
        for iy in range(Ny):
            i_sublattice1 = site_index(ix, iy, 0)
            i_sublattice2 = site_index(ix, iy, 1)

            neighbors[i_sublattice1] = [
                site_index(ix, iy, 1),
                site_index(ix - 1, iy, 1),
                site_index(ix, iy - 1, 1),
            ]

            neighbors[i_sublattice2] = [
                site_index(ix, iy, 0),
                site_index(ix + 1, iy, 0),
                site_index(ix, iy + 1, 0),
            ]

    return neighbors


def make_bond_neighbors(neighbors):
    """Give both directions of each physical bond the same bond index."""
    bond_neighbors = np.empty_like(neighbors)
    bond_indices = {}
    number_bonds = 0

    for site in range(len(neighbors)):
        for neighbor_index, neighbor in enumerate(neighbors[site]):
            bond = (min(site, neighbor), max(site, neighbor))

            if bond not in bond_indices:
                bond_indices[bond] = number_bonds
                number_bonds += 1

            bond_neighbors[site, neighbor_index] = bond_indices[bond]

    return bond_neighbors, number_bonds


def initialize_spins(neighbors, rng_seed=101):
    n_sites = neighbors.shape[0]
    rng = np.random.default_rng(seed=rng_seed)
    return rng.choice([-1, 1], n_sites)
