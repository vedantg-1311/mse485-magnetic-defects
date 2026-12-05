import numpy as np
from numba import jit

@jit(nopython = True)
def make_honeycomb_neighbors(Nx, Ny):
    # Atom i has 3 neighbors, stored in neighbors[i]
    # Each unit cell has 2 Cr atoms. Cr-I interactions are ignored here. 
    n_sites = 2*Nx*Ny
    neighbors = np.empty((n_sites,3), dtype=int)

    def site_index(ix, iy, sublattice):
        return ((ix % Nx) * Ny + (iy % Ny) * Nx) * 2 + sublattice

    for ix in range(Nx):
        for iy in range(Ny):
            i_sublattice1 = site_index(ix, iy, 0)
            i_sublattice2 = site_index(ix, iy, 1)

            neighbors[i_sublattice1] = [
                site_index(ix, iy, 1), #The other Cr atom in the sublattice
                site_index(ix - 1, iy, 1), #1 to the left
                site_index(ix, iy - 1, 1) #1 down
            ]

            neighbors[i_sublattice2] = [site_index(ix, iy, 0), site_index(ix + 1, iy, 0), site_index(ix, iy + 1, 0)]

    return neighbors

def initialize_spins(neighbors, rng_seed = 101):
    n_sites = neighbors.shape[0]

    rng = np.random.default_rng(seed = rng_seed)
    spins = rng.choice([-1,1], n_sites)

    return spins 