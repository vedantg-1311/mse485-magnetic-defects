import numpy as np

from config import J_RATIO_O_ATTACHED, J_RATIO_O_SUBSTITUTED
from defects import add_defects, neighbor_J, occupied_sites
from lattice import initialize_spins, make_honeycomb_neighbors


def test_honeycomb_lattice():
    neighbors = make_honeycomb_neighbors(4, 4)

    assert neighbors.shape == (32, 3)
    assert all(i in neighbors[j] for i, row in enumerate(neighbors) for j in row)


def test_initialize_spins():
    neighbors = make_honeycomb_neighbors(4, 4)
    spins = initialize_spins(neighbors)

    assert len(spins) == len(neighbors)
    assert np.all(np.isin(spins, [-1, 1]))


def test_vacancies():
    neighbors = make_honeycomb_neighbors(4, 4)
    defect_neighbors, site_type = add_defects(neighbors, 0.25, "vacancy")
    occupied = occupied_sites(site_type)
    couplings = neighbor_J(defect_neighbors, site_type)

    assert np.sum(~occupied) == 8
    assert np.all(couplings[~occupied] == 0)


def test_oxygen_couplings():
    neighbors = make_honeycomb_neighbors(4, 4)

    attached_neighbors, attached_types = add_defects(
        neighbors, 0.25, "oxygen_attached"
    )
    attached_J = neighbor_J(attached_neighbors, attached_types)

    substituted_neighbors, substituted_types = add_defects(
        neighbors, 0.25, "oxygen_substituted"
    )
    substituted_J = neighbor_J(substituted_neighbors, substituted_types)

    assert np.allclose(
        attached_J[attached_types == "oxygen_attached"], J_RATIO_O_ATTACHED
    )
    assert np.allclose(
        substituted_J[substituted_types == "oxygen_substituted"],
        J_RATIO_O_SUBSTITUTED,
    )
