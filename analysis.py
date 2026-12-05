"""Analysis functions for Monte Carlo measurements."""

import numpy as np

from observables import heat_capacity, susceptibility


def summarize_measurements(energies, magnetizations, temperature, number_occupied):
    """Calculate the main thermodynamic quantities from one simulation."""
    energies = np.asarray(energies)
    magnetizations = np.asarray(magnetizations)

    return {
        "energy_per_site": np.mean(energies) / number_occupied,
        "magnetization_per_site": np.mean(np.abs(magnetizations))
        / number_occupied,
        "heat_capacity": heat_capacity(energies, temperature, number_occupied),
        "susceptibility": susceptibility(
            magnetizations, temperature, number_occupied
        ),
    }


def autocorrelation_time(values):
    """Estimate autocorrelation time by summing until correlation becomes negative."""
    values = np.asarray(values)
    centered_values = values - np.mean(values)
    number_values = len(values)

    correlation = np.correlate(centered_values, centered_values, mode="full")
    correlation = correlation[number_values - 1 :]
    correlation = correlation / np.arange(number_values, 0, -1)
    correlation = correlation / correlation[0]

    tau = 0.5
    for value in correlation[1:]:
        if value <= 0:
            break
        tau += value

    return tau


def independent_samples_per_second(number_samples, tau, runtime):
    """Estimate the number of independent samples produced each second."""
    return number_samples / (2.0 * tau * runtime)


def peak_temperature(temperatures, values):
    """Return the sampled temperature where a quantity is largest."""
    return np.asarray(temperatures)[np.argmax(values)]
