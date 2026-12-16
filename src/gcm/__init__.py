"""Generalized Cell Mapping (GCM) library for global dynamical systems analysis."""

from __future__ import annotations

from typing import Any

from .dynamics import (
    SYSTEM_REGISTRY,
    DynamicalSystem,
    additive_noise_on_last_axis,
    bistable_1d,
    double_well_duffing,
    duffing_oscillator,
    fractional_oscillator,
    get_system,
    henon_map,
    lorenz_system,
    van_der_pol,
)
from .grid import CellGrid
from .integrators import (
    StepSchedule,
    compute_step_schedule,
    integrate_map,
    integrate_ode,
    integrate_sde,
)
from .markov import (
    DistributionEvolution,
    compute_absorption_probabilities,
    compute_marginals,
    compute_stationary_distribution,
    evolve_distribution,
    marginal_density,
)
from .model import CellMapping, MappingConfig, build_cell_mapping
from .notifications import EmailConfig, send_completion_email
from .topology import TopologyAnalysis, analyze_topology

__version__ = "2.1.0"

_LAZY_VISUALIZATION = {
    "plot_absorption_2d",
    "plot_density_2d",
    "plot_marginals_1d",
    "plot_topology",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_VISUALIZATION:
        from . import visualization

        return getattr(visualization, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "SYSTEM_REGISTRY",
    "CellGrid",
    "CellMapping",
    "DistributionEvolution",
    "DynamicalSystem",
    "EmailConfig",
    "MappingConfig",
    "StepSchedule",
    "TopologyAnalysis",
    "additive_noise_on_last_axis",
    "analyze_topology",
    "bistable_1d",
    "build_cell_mapping",
    "compute_absorption_probabilities",
    "compute_marginals",
    "compute_stationary_distribution",
    "compute_step_schedule",
    "double_well_duffing",
    "duffing_oscillator",
    "evolve_distribution",
    "fractional_oscillator",
    "get_system",
    "henon_map",
    "integrate_map",
    "integrate_ode",
    "integrate_sde",
    "lorenz_system",
    "marginal_density",
    "plot_absorption_2d",
    "plot_density_2d",
    "plot_marginals_1d",
    "plot_topology",
    "send_completion_email",
    "van_der_pol",
]
