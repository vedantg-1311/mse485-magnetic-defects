"""Shared configuration for the MSE 485 Monte Carlo simulations.

All temperatures and interaction energies are expressed in reduced units with
``k_B = 1`` and the pristine nearest-neighbor coupling ``J = 1``.

The pilot settings are intended for debugging and validation.  Production
settings should only be used after the pristine model reproduces the expected
honeycomb-lattice transition near ``T_c* = 1.519``.
"""

from dataclasses import dataclass
from math import log, sqrt
from typing import Final, Tuple

# Reduced-unit conventions and reference values.
K_B: Final[float] = 1.0
J_PRISTINE: Final[float] = 1.0
HONEYCOMB_TC_REDUCED: Final[float] = 2.0 / log(2.0 + sqrt(3.0))

# Coarse-grained oxygen-defect coupling ratios inferred from the effective
# exchange values reported by Sainbileg, Batsaikhan, and Hayashi (2020):
# pristine = 1.33 meV, O-attached = 1.27 meV, O-substituted = 4.31 meV.
J_RATIO_O_ATTACHED: Final[float] = 1.27 / 1.33
J_RATIO_O_SUBSTITUTED: Final[float] = 4.31 / 1.33

DEFECT_TYPES: Final[Tuple[str, ...]] = (
    "pristine",
    "vacancy",
    "oxygen_attached",
    "oxygen_substituted",
)


def _linspace(start: float, stop: float, count: int) -> Tuple[float, ...]:
    """Return ``count`` evenly spaced values including both endpoints."""

    if count < 2:
        raise ValueError("A temperature grid requires at least two values.")
    step = (stop - start) / (count - 1)
    return tuple(start + index * step for index in range(count))


@dataclass(frozen=True)
class SimulationConfig:
    """Parameter grid and run controls for a collection of simulations."""

    lattice_sizes: Tuple[int, ...]
    temperatures: Tuple[float, ...]
    defect_concentrations: Tuple[float, ...]
    equilibration_sweeps: int
    measurement_sweeps: int
    sample_interval: int
    disorder_realizations: int
    seeds: Tuple[int, ...]
    pristine_coupling: float = J_PRISTINE
    oxygen_attached_ratio: float = J_RATIO_O_ATTACHED
    oxygen_substituted_ratio: float = J_RATIO_O_SUBSTITUTED

    def __post_init__(self) -> None:
        if not self.lattice_sizes or any(size <= 0 for size in self.lattice_sizes):
            raise ValueError("All lattice sizes must be positive integers.")
        if not self.temperatures or any(temp <= 0 for temp in self.temperatures):
            raise ValueError("All temperatures must be positive.")
        if any(not 0.0 <= concentration < 1.0 for concentration in self.defect_concentrations):
            raise ValueError("Defect concentrations must lie in [0, 1).")
        if self.equilibration_sweeps < 0:
            raise ValueError("Equilibration sweeps cannot be negative.")
        if self.measurement_sweeps <= 0:
            raise ValueError("Measurement sweeps must be positive.")
        if self.sample_interval <= 0:
            raise ValueError("Sample interval must be positive.")
        if self.disorder_realizations <= 0:
            raise ValueError("At least one disorder realization is required.")
        if not self.seeds:
            raise ValueError("At least one random seed is required.")

    @property
    def samples_per_run(self) -> int:
        """Number of recorded measurements in one production trajectory."""

        return self.measurement_sweeps // self.sample_interval


# Fast settings for debugging, unit tests, and the first pristine-model scan.
PILOT_CONFIG: Final[SimulationConfig] = SimulationConfig(
    lattice_sizes=(8, 16),
    temperatures=_linspace(1.0, 2.0, 21),
    defect_concentrations=(0.0, 0.10, 0.20),
    equilibration_sweeps=2_000,
    measurement_sweeps=10_000,
    sample_interval=10,
    disorder_realizations=1,
    seeds=(48501,),
)


# Intended final grid.  Convergence should be checked before these values are
# treated as sufficient, especially near the transition temperature.
PRODUCTION_CONFIG: Final[SimulationConfig] = SimulationConfig(
    lattice_sizes=(16, 32, 64),
    temperatures=_linspace(0.2, 2.2, 41),
    defect_concentrations=(0.0, 0.10, 0.20, 0.30),
    equilibration_sweeps=10_000,
    measurement_sweeps=50_000,
    sample_interval=10,
    disorder_realizations=5,
    seeds=(48501, 48502, 48503, 48504, 48505),
)
