import numpy as np

from analysis import (
    autocorrelation_time,
    independent_samples_per_second,
    peak_temperature,
    summarize_measurements,
)


def test_measurement_summary():
    results = summarize_measurements(
        energies=[-1.0, 1.0],
        magnetizations=[0.0, 2.0],
        temperature=1.0,
        number_occupied=2,
    )

    assert results["energy_per_site"] == 0
    assert results["magnetization_per_site"] == 0.5
    assert np.isclose(results["heat_capacity"], 0.5)
    assert np.isclose(results["susceptibility"], 0.5)


def test_autocorrelation_and_sampling_rate():
    tau = autocorrelation_time([1.0, -1.0, 1.0, -1.0])

    assert tau == 0.5
    assert independent_samples_per_second(100, tau=2.0, runtime=5.0) == 5


def test_peak_temperature():
    temperatures = [1.0, 1.5, 2.0]
    values = [1.0, 3.0, 2.0]

    assert peak_temperature(temperatures, values) == 1.5
