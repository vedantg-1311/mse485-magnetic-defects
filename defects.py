import numpy as np

from config import J_PRISTINE, J_RATIO_O_ATTACHED, J_RATIO_O_SUBSTITUTED


def add_defects(neighbors, bond_neighbors, defect_concentration,
                defect_type="pristine", rng_seed=42):
    """Add site vacancies or oxygen-modified bonds to the lattice."""
    n_sites = neighbors.shape[0]
    number_bonds = np.max(bond_neighbors) + 1

    neighbors_defect = neighbors.copy()
    site_type = np.full(n_sites, "Cr", dtype="<U20")
    bond_type = np.full(number_bonds, "pristine", dtype="<U20")

    rng = np.random.default_rng(seed=rng_seed)

    if defect_type == "vacancy":
        n_defects = int(n_sites * defect_concentration)
        defect_sites = rng.choice(n_sites, n_defects, replace=False)

        neighbors_defect[defect_sites] = -1
        neighbors_to_update = np.isin(neighbors_defect, defect_sites)
        neighbors_defect[neighbors_to_update] = -1
        site_type[defect_sites] = "vacancy"

    elif defect_type in ("oxygen_attached", "oxygen_substituted"):
        n_defects = int(number_bonds * defect_concentration)
        defect_bonds = rng.choice(number_bonds, n_defects, replace=False)
        bond_type[defect_bonds] = defect_type

    return neighbors_defect, site_type, bond_type


def occupied_sites(site_type):
    """Return True for sites containing a magnetic Cr spin."""
    return site_type != "vacancy"


def neighbor_J(neighbors, bond_neighbors, site_type, bond_type):
    """Return the interaction strength associated with each neighbor entry."""
    n_sites = neighbors.shape[0]
    couplings = np.zeros_like(neighbors, dtype=float)

    bond_couplings = {
        "pristine": J_PRISTINE,
        "oxygen_attached": J_PRISTINE * J_RATIO_O_ATTACHED,
        "oxygen_substituted": J_PRISTINE * J_RATIO_O_SUBSTITUTED,
    }

    for site in range(n_sites):
        if site_type[site] == "vacancy":
            continue

        for neighbor_index, neighbor in enumerate(neighbors[site]):
            if neighbor < 0:
                continue

            bond_index = bond_neighbors[site, neighbor_index]
            couplings[site, neighbor_index] = bond_couplings[bond_type[bond_index]]

    return couplings
