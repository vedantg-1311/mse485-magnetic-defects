import numpy as np

from config import J_PRISTINE, J_RATIO_O_ATTACHED, J_RATIO_O_SUBSTITUTED


def add_defects(neighbors, defect_concentration, defect_type="vacancy", rng_seed=42):
    n_sites = neighbors.shape[0]
    n_defects = int(n_sites * defect_concentration)
    neighbors_defect = neighbors.copy()

    rng = np.random.default_rng(seed=rng_seed)
    defect_sites = rng.choice(n_sites, n_defects, replace=False)

    if defect_type == "vacancy":
        neighbors_defect[defect_sites] = -1
        neighbors_to_update = np.isin(neighbors_defect, defect_sites)
        neighbors_defect[neighbors_to_update] = -1

    site_type = np.full(n_sites, "Cr", dtype="<U20")
    site_type[defect_sites] = defect_type

    return neighbors_defect, site_type


def occupied_sites(site_type):
    """Return True for sites containing a magnetic Cr spin."""
    return site_type != "vacancy"


def neighbor_J(neighbors, site_type, J_values=None):
    # Return an array shaped like neighbors containing each bond coupling.
    if J_values is None:
        J_values = DEFAULT_J_VALUES

    n_sites = neighbors.shape[0]
    couplings = np.zeros_like(neighbors, dtype=float)

    for i in range(n_sites):
        i_type = site_type[i]

        if i_type == "vacancy":
            continue

        for k in range(len(neighbors[i])):
            if neighbors[i, k] < 0:
                continue

            neighbor_type = site_type[neighbors[i, k]]
            if neighbor_type == "vacancy":
                continue

            couplings[i, k] = J_values[i_type][neighbor_type]

    return couplings


DEFAULT_J_VALUES = {
    "Cr": {
        "Cr": J_PRISTINE,
        "vacancy": 0.0,
        "oxygen_attached": J_RATIO_O_ATTACHED,
        "oxygen_substituted": J_RATIO_O_SUBSTITUTED,
    },
    "vacancy": {
        "Cr": 0.0,
        "vacancy": 0.0,
        "oxygen_attached": 0.0,
        "oxygen_substituted": 0.0,
    },
    "oxygen_attached": {
        "Cr": J_RATIO_O_ATTACHED,
        "vacancy": 0.0,
        "oxygen_attached": J_RATIO_O_ATTACHED,
        "oxygen_substituted": J_RATIO_O_SUBSTITUTED,
    },
    "oxygen_substituted": {
        "Cr": J_RATIO_O_SUBSTITUTED,
        "vacancy": 0.0,
        "oxygen_attached": J_RATIO_O_SUBSTITUTED,
        "oxygen_substituted": J_RATIO_O_SUBSTITUTED,
    },
}
