import numpy as np

from observables import (
    energy_per_site,
    heat_capacity,
    magnetization_per_site,
    susceptibility,
    total_energy,
    total_magnetization,
)


def test_magnetization():
    spins = np.array([1, 1])
    occupied = np.array([True, True])

    assert total_magnetization(spins, occupied) == 2
    assert magnetization_per_site(spins, occupied) == 1


def test_energy_of_one_bond():
    occupied = np.array([True, True])
    neighbors = np.array([[1], [0]])
    couplings = np.array([[1.0], [1.0]])

    aligned_spins = np.array([1, 1])
    opposite_spins = np.array([1, -1])

    assert total_energy(aligned_spins, occupied, neighbors, couplings) == -1
    assert total_energy(opposite_spins, occupied, neighbors, couplings) == 1
    assert energy_per_site(aligned_spins, occupied, neighbors, couplings) == -0.5


def test_vacancy():
    spins = np.array([1, -1])
    occupied = np.array([True, False])
    neighbors = np.array([[1], [0]])
    couplings = np.array([[1.0], [1.0]])

    assert total_magnetization(spins, occupied) == 1
    assert total_energy(spins, occupied, neighbors, couplings) == 0


def test_modified_bond():
    spins = np.array([1, 1])
    occupied = np.array([True, True])
    neighbors = np.array([[1], [0]])
    couplings = np.array([[3.24], [3.24]])

    assert np.isclose(total_energy(spins, occupied, neighbors, couplings), -3.24)


def test_heat_capacity_and_susceptibility():
    energies = np.array([-1.0, 1.0])
    magnetizations = np.array([0.0, 2.0])

    assert np.isclose(heat_capacity(energies, 1.0, 2), 0.5)
    assert np.isclose(susceptibility(magnetizations, 1.0, 2), 0.5)
