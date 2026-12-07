import numpy as np

from config import J_PRISTINE, J_RATIO_O_ATTACHED, J_RATIO_O_SUBSTITUTED
from defects import add_defects, neighbor_J, occupied_sites
from lattice import initialize_spins, make_bond_neighbors, make_honeycomb_neighbors


def test_honeycomb_lattice():
    neighbors = make_honeycomb_neighbors(4, 4)
    bond_neighbors, number_bonds = make_bond_neighbors(neighbors)

    assert neighbors.shape == (32, 3)
    assert bond_neighbors.shape == neighbors.shape
    assert number_bonds == 48
    assert all(i in neighbors[j] for i, row in enumerate(neighbors) for j in row)


def test_initialize_spins():
    neighbors = make_honeycomb_neighbors(4, 4)
    spins = initialize_spins(neighbors)

    assert len(spins) == len(neighbors)
    assert np.all(np.isin(spins, [-1, 1]))


def test_vacancies():
    neighbors = make_honeycomb_neighbors(4, 4)
    bond_neighbors, _ = make_bond_neighbors(neighbors)
    defect_neighbors, site_type, bond_type = add_defects(
        neighbors, bond_neighbors, 0.25, "vacancy"
    )
    occupied = occupied_sites(site_type)
    couplings = neighbor_J(
        defect_neighbors, bond_neighbors, site_type, bond_type
    )

    assert np.sum(~occupied) == 8
    assert np.all(couplings[~occupied] == 0)
    assert np.all(couplings[defect_neighbors == -1] == 0)


def test_oxygen_couplings():
    neighbors = make_honeycomb_neighbors(4, 4)
    bond_neighbors, number_bonds = make_bond_neighbors(neighbors)

    attached_neighbors, attached_sites, attached_bonds = add_defects(
        neighbors, bond_neighbors, 0.25, "oxygen_attached"
    )
    attached_J = neighbor_J(
        attached_neighbors, bond_neighbors, attached_sites, attached_bonds
    )

    substituted_neighbors, substituted_sites, substituted_bonds = add_defects(
        neighbors, bond_neighbors, 0.25, "oxygen_substituted"
    )
    substituted_J = neighbor_J(
        substituted_neighbors,
        bond_neighbors,
        substituted_sites,
        substituted_bonds,
    )

    attached_ids = np.where(attached_bonds == "oxygen_attached")[0]
    substituted_ids = np.where(substituted_bonds == "oxygen_substituted")[0]

    assert len(attached_ids) == int(0.25 * number_bonds)
    assert len(substituted_ids) == int(0.25 * number_bonds)
    assert np.allclose(
        attached_J[np.isin(bond_neighbors, attached_ids)],
        J_PRISTINE * J_RATIO_O_ATTACHED,
    )
    assert np.allclose(
        substituted_J[np.isin(bond_neighbors, substituted_ids)],
        J_PRISTINE * J_RATIO_O_SUBSTITUTED,
    )
