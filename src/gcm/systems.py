"""Built-in nonlinear dynamical systems (ODEs, SDEs, and discrete maps).

All vector fields accept ``(t, y)`` where ``y`` has shape ``(N, d)`` and return an array
of shape ``(N, d)`` (or backend-compatible tensor when using PyTorch/CuPy).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np

VectorField = Callable[[float, Any], Any]
DiffusionField = Callable[[float, Any], Any]


def duffing_oscillator(
    amplitude: float = 2.5,
    omega: float = 1.04,
    damping: float = 0.32,
    linear_stiffness: float = 1.0,
    cubic_stiffness: float = 0.05,
    mass: float = 2.56,
) -> VectorField:
    """Forced Duffing oscillator from original ``V1_tode.m``.

    .. math::
        \\dot{x}_1 = x_2, \\qquad
        \\dot{x}_2 = \\frac{A \\cos(\\omega t) - c x_2 - k x_1 - \\beta x_1^3}{m}
    """

    def rhs(t: float, y: Any) -> Any:
        x1 = y[:, 0]
        x2 = y[:, 1]
        dx1 = x2
        dx2 = (
            amplitude * math.cos(omega * t)
            - damping * x2
            - linear_stiffness * x1
            - cubic_stiffness * (x1 ** 3)
        ) / mass
        return _stack_columns(y, dx1, dx2)

    return rhs


def fractional_oscillator(
    damping: float = 0.5,
    forcing_amplitude: float = 0.25,
    omega: float = 1.0,
) -> VectorField:
    """Nonlinear oscillator with quadratic damping and fractional stiffness from ``V1_GPU_tode.m``.

    .. math::
        \\dot{x}_1 = x_2, \\qquad
        \\dot{x}_2 = -c \\operatorname{sign}(x_2) x_2^2 + x_1 - \\operatorname{sign}(x_1) |x_1|^{4/3}
                     + A \\cos(\\omega t)
    """

    def rhs(t: float, y: Any) -> Any:
        x1 = y[:, 0]
        x2 = y[:, 1]
        dx1 = x2
        dx2 = (
            -damping * _sign(x2) * (x2 ** 2)
            + x1
            - _sign(x1) * (_abs(x1) ** (4.0 / 3.0))
            + forcing_amplitude * math.cos(omega * t)
        )
        return _stack_columns(y, dx1, dx2)

    return rhs


def fractional_oscillator_diffusion(scale: float = math.sqrt(2.0 * 0.006)) -> DiffusionField:
    """Additive diffusion term for ``fractional_oscillator`` from ``V2_GPU_tode.m``.

    Applies noise exclusively to the velocity component :math:`\\dot{x}_2`.
    """

    def diff(t: float, y: Any) -> Any:
        zeros = y[:, 0] * 0.0
        g2 = zeros + scale
        return _stack_columns(y, zeros, g2)

    return diff


def double_well_duffing(
    damping: float = 0.25,
    forcing_amplitude: float = 0.0,
    omega: float = 1.0,
) -> VectorField:
    """Classic double-well Duffing oscillator with two attractors at ``(±1, 0)`` and saddle at ``(0, 0)``.

    .. math::
        \\dot{x}_1 = x_2, \\qquad
        \\dot{x}_2 = x_1 - x_1^3 - \\delta x_2 + \\gamma \\cos(\\omega t)
    """

    def rhs(t: float, y: Any) -> Any:
        x1 = y[:, 0]
        x2 = y[:, 1]
        forcing = forcing_amplitude * math.cos(omega * t) if forcing_amplitude != 0.0 else 0.0
        dx1 = x2
        dx2 = x1 - (x1 ** 3) - damping * x2 + forcing
        return _stack_columns(y, dx1, dx2)

    return rhs


def van_der_pol(mu: float = 1.0) -> VectorField:
    """Van der Pol oscillator with a stable limit cycle and unstable origin.

    .. math::
        \\dot{x}_1 = x_2, \\qquad \\dot{x}_2 = \\mu (1 - x_1^2) x_2 - x_1
    """

    def rhs(t: float, y: Any) -> Any:
        x1 = y[:, 0]
        x2 = y[:, 1]
        dx1 = x2
        dx2 = mu * (1.0 - x1 ** 2) * x2 - x1
        return _stack_columns(y, dx1, dx2)

    return rhs


def lorenz_system(
    sigma: float = 10.0,
    rho: float = 14.0,
    beta: float = 8.0 / 3.0,
) -> VectorField:
    """3D Lorenz system from original ``V1_tode.m``.

    .. math::
        \\dot{x}_1 = \\sigma(x_2 - x_1), \\quad
        \\dot{x}_2 = x_1(\\rho - x_3) - x_2, \\quad
        \\dot{x}_3 = x_1 x_2 - \\beta x_3
    """

    def rhs(t: float, y: Any) -> Any:
        x1 = y[:, 0]
        x2 = y[:, 1]
        x3 = y[:, 2]
        dx1 = sigma * (x2 - x1)
        dx2 = x1 * (rho - x3) - x2
        dx3 = x1 * x2 - beta * x3
        return _stack_columns(y, dx1, dx2, dx3)

    return rhs


def henon_map(a: float = 1.4, b: float = 0.3) -> VectorField:
    """2D discrete Hénon map from original ``V1_tode.m``.

    .. math::
        x_1' = a - x_1^2 + b x_2, \\qquad x_2' = x_1
    """

    def step(t: float, y: Any) -> Any:
        x1 = y[:, 0]
        x2 = y[:, 1]
        nx1 = a - (x1 ** 2) + b * x2
        nx2 = x1
        return _stack_columns(y, nx1, nx2)

    return step


def bistable_1d(linear: float = 1.0, cubic: float = 1.0) -> VectorField:
    """1D bistable pitchfork system ``dx/dt = a*x - b*x^3`` with attractors at ``±sqrt(a/b)``."""

    def rhs(t: float, y: Any) -> Any:
        x = y[:, 0]
        dx = linear * x - cubic * (x ** 3)
        return _stack_columns(y, dx)

    return rhs


def additive_noise_on_last_dim(scale: float = 1.0) -> DiffusionField:
    """Additive white noise applied to the last state variable (e.g., velocity/acceleration)."""

    def diff(t: float, y: Any) -> Any:
        d = y.shape[1]
        cols = [y[:, 0] * 0.0 for _ in range(d - 1)]
        cols.append(y[:, 0] * 0.0 + scale)
        return _stack_columns(y, *cols)

    return diff


@dataclass(frozen=True)
class SystemPreset:
    """Ready-to-run preset for CLI and example scripts."""

    name: str
    description: str
    mode: Literal["ode", "sde", "map"]
    dimension: int
    default_large_cells: tuple[int, ...]
    default_small_cells: tuple[int, ...]
    default_state_space: tuple[tuple[float, float], ...]
    default_step_size: float
    default_mapping_time: float
    rhs_factory: Callable[[], VectorField]
    diffusion_factory: Callable[[], DiffusionField] | None = None
    default_noise_intensity: float = 0.0
    default_mc: int = 1


BUILTIN_SYSTEMS: dict[str, SystemPreset] = {
    "duffing": SystemPreset(
        name="duffing",
        description="Forced Duffing oscillator (2D ODE from V1_tode.m)",
        mode="ode",
        dimension=2,
        default_large_cells=(60, 60),
        default_small_cells=(3, 3),
        default_state_space=((-10.0, 10.0), (-10.0, 10.0)),
        default_step_size=0.05,
        default_mapping_time=2.0 * math.pi / 1.04,
        rhs_factory=duffing_oscillator,
    ),
    "double_well": SystemPreset(
        name="double_well",
        description="Damped double-well Duffing oscillator (2D ODE with two attractors & saddle)",
        mode="ode",
        dimension=2,
        default_large_cells=(80, 80),
        default_small_cells=(3, 3),
        default_state_space=((-2.0, 2.0), (-2.0, 2.0)),
        default_step_size=0.05,
        default_mapping_time=1.0,
        rhs_factory=double_well_duffing,
    ),
    "fractional": SystemPreset(
        name="fractional",
        description="Nonlinear oscillator with quadratic damping & fractional stiffness (2D ODE)",
        mode="ode",
        dimension=2,
        default_large_cells=(60, 60),
        default_small_cells=(3, 3),
        default_state_space=((-3.0, 3.0), (-3.0, 3.0)),
        default_step_size=0.02,
        default_mapping_time=1.0,
        rhs_factory=fractional_oscillator,
    ),
    "fractional_sde": SystemPreset(
        name="fractional_sde",
        description="Stochastic fractional nonlinear oscillator (2D SDE from V2_GPU_tode.m)",
        mode="sde",
        dimension=2,
        default_large_cells=(50, 50),
        default_small_cells=(2, 2),
        default_state_space=((-3.0, 3.0), (-3.0, 3.0)),
        default_step_size=0.02,
        default_mapping_time=0.5,
        rhs_factory=fractional_oscillator,
        diffusion_factory=fractional_oscillator_diffusion,
        default_noise_intensity=0.1,
        default_mc=4,
    ),
    "van_der_pol": SystemPreset(
        name="van_der_pol",
        description="Van der Pol limit-cycle oscillator (2D ODE)",
        mode="ode",
        dimension=2,
        default_large_cells=(60, 60),
        default_small_cells=(3, 3),
        default_state_space=((-3.5, 3.5), (-3.5, 3.5)),
        default_step_size=0.05,
        default_mapping_time=1.0,
        rhs_factory=van_der_pol,
    ),
    "lorenz": SystemPreset(
        name="lorenz",
        description="3D Lorenz system (from V1_tode.m)",
        mode="ode",
        dimension=3,
        default_large_cells=(20, 20, 20),
        default_small_cells=(2, 2, 2),
        default_state_space=((-20.0, 20.0), (-25.0, 25.0), (0.0, 40.0)),
        default_step_size=0.01,
        default_mapping_time=0.2,
        rhs_factory=lorenz_system,
    ),
    "henon": SystemPreset(
        name="henon",
        description="2D discrete Hénon map (from V1_tode.m)",
        mode="map",
        dimension=2,
        default_large_cells=(100, 100),
        default_small_cells=(3, 3),
        default_state_space=((-2.0, 2.0), (-2.0, 2.0)),
        default_step_size=1.0,
        default_mapping_time=1.0,
        rhs_factory=henon_map,
    ),
    "bistable_1d": SystemPreset(
        name="bistable_1d",
        description="1D bistable pitchfork ODE dx/dt = x - x^3",
        mode="ode",
        dimension=1,
        default_large_cells=(100,),
        default_small_cells=(4,),
        default_state_space=((-2.0, 2.0),),
        default_step_size=0.02,
        default_mapping_time=0.5,
        rhs_factory=bistable_1d,
    ),
}


# Backend-agnostic small helpers (work seamlessly on NumPy, PyTorch, and CuPy arrays)
def _is_torch(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _stack_columns(ref: Any, *cols: Any) -> Any:
    if _is_torch(ref):
        import torch

        return torch.stack(cols, dim=-1)
    if type(ref).__module__.startswith("cupy"):
        import cupy as cp

        return cp.stack(cols, axis=-1)
    return np.stack(cols, axis=-1)


def _sign(x: Any) -> Any:
    if _is_torch(x):
        import torch

        return torch.sign(x)
    if type(x).__module__.startswith("cupy"):
        import cupy as cp

        return cp.sign(x)
    return np.sign(x)


def _abs(x: Any) -> Any:
    if _is_torch(x):
        import torch

        return torch.abs(x)
    if type(x).__module__.startswith("cupy"):
        import cupy as cp

        return cp.abs(x)
    return np.abs(x)
