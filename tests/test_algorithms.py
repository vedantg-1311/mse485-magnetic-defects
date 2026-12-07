import numpy as np

from metropolis import energy_change, metropolis_sweep, metropolis_update
from simulation import (
    run_metropolis_simulation,
    run_swendsen_wang_simulation,
    run_wolff_simulation,
)
from swendsen_wang import swendsen_wang_update
from wolff import bond_probability, wolff_sweep, wolff_update


def two_site_system(spins, coupling=1.0):
    spins = np.array(spins)
    occupied = np.array([True, True])
    neighbors = np.array([[1], [0]])
    couplings = np.array([[coupling], [coupling]])
    return spins, occupied, neighbors, couplings


def test_energy_change():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])

    assert energy_change(spins, occupied, neighbors, couplings, 0) == 2


def test_favorable_flip_is_accepted():
    spins, occupied, neighbors, couplings = two_site_system([1, -1])
    rng = np.random.default_rng(1)

    accepted = metropolis_update(
        spins, occupied, neighbors, couplings, temperature=1.0, rng=rng
    )

    assert accepted
    assert abs(np.sum(spins)) == 2


def test_unfavorable_flip_is_rejected_at_low_temperature():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])
    original_spins = spins.copy()
    rng = np.random.default_rng(1)

    accepted = metropolis_update(
        spins, occupied, neighbors, couplings, temperature=1e-6, rng=rng
    )

    assert not accepted
    assert np.array_equal(spins, original_spins)


def test_vacant_site_is_not_updated():
    spins, occupied, neighbors, couplings = two_site_system([1, -1])
    occupied[1] = False
    vacant_spin = spins[1]
    rng = np.random.default_rng(1)

    metropolis_update(spins, occupied, neighbors, couplings, 1.0, rng)

    assert spins[1] == vacant_spin


def test_modified_coupling_and_sweep():
    spins, occupied, neighbors, couplings = two_site_system([1, 1], coupling=3.24)
    rng = np.random.default_rng(1)

    assert np.isclose(energy_change(spins, occupied, neighbors, couplings, 0), 6.48)
    assert metropolis_sweep(spins, occupied, neighbors, couplings, 1e-6, rng) == 0


def test_metropolis_simulation():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])
    original_occupied = occupied.copy()
    rng = np.random.default_rng(1)

    results = run_metropolis_simulation(
        spins,
        occupied,
        neighbors,
        couplings,
        temperature=1.0,
        equilibration_sweeps=2,
        measurement_sweeps=10,
        sample_interval=2,
        rng=rng,
    )

    assert len(results["energies"]) == 5
    assert len(results["magnetizations"]) == 5
    assert results["runtime"] >= 0
    assert np.array_equal(occupied, original_occupied)


def test_wolff_bond_probability():
    weak_probability = bond_probability(1.0, temperature=1.0)
    strong_probability = bond_probability(3.0, temperature=1.0)

    assert bond_probability(0.0, temperature=1.0) == 0.0
    assert strong_probability > weak_probability


def test_wolff_aligned_pair_at_low_temperature():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])
    rng = np.random.default_rng(1)

    cluster_size = wolff_update(
        spins, occupied, neighbors, couplings, temperature=1e-6, rng=rng
    )

    assert cluster_size == 2
    assert np.array_equal(spins, [-1, -1])


def test_wolff_opposite_spins_do_not_join():
    spins, occupied, neighbors, couplings = two_site_system([1, -1])
    rng = np.random.default_rng(1)

    cluster_size = wolff_update(
        spins, occupied, neighbors, couplings, temperature=1.0, rng=rng
    )

    assert cluster_size == 1


def test_wolff_does_not_flip_vacancy():
    spins, occupied, neighbors, couplings = two_site_system([1, -1])
    occupied[1] = False
    vacant_spin = spins[1]
    rng = np.random.default_rng(1)

    wolff_update(
        spins, occupied, neighbors, couplings, temperature=1.0, rng=rng
    )

    assert spins[1] == vacant_spin


def test_wolff_sweep():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])
    rng = np.random.default_rng(1)

    flipped_spins, number_clusters = wolff_sweep(
        spins, occupied, neighbors, couplings, temperature=1.0, rng=rng
    )

    assert 1 <= flipped_spins <= np.sum(occupied)
    assert number_clusters == 1


def test_wolff_simulation():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])
    original_occupied = occupied.copy()
    rng = np.random.default_rng(1)

    results = run_wolff_simulation(
        spins,
        occupied,
        neighbors,
        couplings,
        temperature=1.0,
        equilibration_sweeps=2,
        measurement_sweeps=10,
        sample_interval=2,
        rng=rng,
    )

    assert len(results["energies"]) == 5
    assert len(results["magnetizations"]) == 5
    assert results["flipped_spins"] >= 10
    assert results["number_clusters"] == 10
    assert results["runtime"] >= 0
    assert np.array_equal(occupied, original_occupied)


def test_wolff_matches_two_site_equilibrium():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])
    temperature = 2.0
    rng = np.random.default_rng(2)

    results = run_wolff_simulation(
        spins,
        occupied,
        neighbors,
        couplings,
        temperature=temperature,
        equilibration_sweeps=1000,
        measurement_sweeps=20000,
        sample_interval=1,
        rng=rng,
    )

    exact_energy = -np.tanh(1.0 / temperature)
    exact_absolute_magnetization = 1.0 + np.tanh(1.0 / temperature)

    assert np.isclose(np.mean(results["energies"]), exact_energy, atol=0.04)
    assert np.isclose(
        np.mean(np.abs(results["magnetizations"])),
        exact_absolute_magnetization,
        atol=0.04,
    )


def test_swendsen_wang_aligned_pair_at_low_temperature():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])
    original_occupied = occupied.copy()
    rng = np.random.default_rng(1)

    flipped_spins, number_clusters = swendsen_wang_update(
        spins, occupied, neighbors, couplings, temperature=1e-6, rng=rng
    )

    assert number_clusters == 1
    assert flipped_spins in (0, 2)
    assert spins[0] == spins[1]
    assert np.array_equal(occupied, original_occupied)


def test_swendsen_wang_opposite_spins_form_separate_clusters():
    spins, occupied, neighbors, couplings = two_site_system([1, -1])
    rng = np.random.default_rng(1)

    _, number_clusters = swendsen_wang_update(
        spins, occupied, neighbors, couplings, temperature=1.0, rng=rng
    )

    assert number_clusters == 2


def test_swendsen_wang_does_not_flip_vacancy():
    spins, occupied, neighbors, couplings = two_site_system([1, -1])
    occupied[1] = False
    vacant_spin = spins[1]
    rng = np.random.default_rng(1)

    _, number_clusters = swendsen_wang_update(
        spins, occupied, neighbors, couplings, temperature=1.0, rng=rng
    )

    assert number_clusters == 1
    assert spins[1] == vacant_spin


def test_swendsen_wang_simulation():
    spins, occupied, neighbors, couplings = two_site_system([1, 1])
    original_occupied = occupied.copy()
    rng = np.random.default_rng(1)

    results = run_swendsen_wang_simulation(
        spins,
        occupied,
        neighbors,
        couplings,
        temperature=1.0,
        equilibration_sweeps=2,
        measurement_sweeps=10,
        sample_interval=2,
        rng=rng,
    )

    assert len(results["energies"]) == 5
    assert len(results["magnetizations"]) == 5
    assert results["number_clusters"] >= 10
    assert results["runtime"] >= 0
    assert np.array_equal(occupied, original_occupied)
