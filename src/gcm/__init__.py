"""Generalized Cell Mapping (GCM) library for global dynamical systems analysis."""

from typing import Any

from .config import GCMConfig
from .grid import CellSpace
from .integrators import compute_step_schedule, integrate_map, integrate_ode, integrate_sde
from .mapping import GCMBuilder, GCMResult, build_gcm
from .notify import send_notification_email
from .qualitative import QualitativeResult, analyze_qualitative
from .quantitative import (
    QuantitativeResult,
    absorption_probabilities,
    compute_marginals,
    evolve_distribution,
    marginal_pdf,
)
from .systems import (
    BUILTIN_SYSTEMS,
    SystemPreset,
    additive_noise_on_last_dim,
    bistable_1d,
    double_well_duffing,
    duffing_oscillator,
    fractional_oscillator,
    fractional_oscillator_diffusion,
    henon_map,
    lorenz_system,
    van_der_pol,
)

__version__ = "2.0.0"

_LAZY_PLOTTING = {
    "plot_marginal_2d",
    "plot_marginals_1d",
    "plot_qualitative",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_PLOTTING:
        from . import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "__version__",
    "BUILTIN_SYSTEMS",
    "CellSpace",
    "GCMBuilder",
    "GCMConfig",
    "GCMResult",
    "QualitativeResult",
    "QuantitativeResult",
    "SystemPreset",
    "absorption_probabilities",
    "additive_noise_on_last_dim",
    "analyze_qualitative",
    "bistable_1d",
    "build_gcm",
    "compute_marginals",
    "compute_step_schedule",
    "double_well_duffing",
    "duffing_oscillator",
    "evolve_distribution",
    "fractional_oscillator",
    "fractional_oscillator_diffusion",
    "henon_map",
    "integrate_map",
    "integrate_ode",
    "integrate_sde",
    "lorenz_system",
    "marginal_pdf",
    "plot_marginal_2d",
    "plot_marginals_1d",
    "plot_qualitative",
    "send_notification_email",
    "van_der_pol",
]
