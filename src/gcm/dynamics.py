"""Dynamical system abstractions and optimized built-in ODE/SDE/Map models.

Every built-in system exposes both:
1. A clean user-facing ``DynamicalSystem`` object with defaults and axis labels, and
2. Zero-allocation Structure-of-Arrays (SoA) in-place kernels ``rhs_soa(t, state, out)``
   for maximum SIMD throughput during vectorized integration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np

DynamicsMode = Literal["ode", "sde", "map"]
VectorField = Callable[[float, Any], Any]
SoAKernel = Callable[[float, np.ndarray, np.ndarray], None]


@dataclass(frozen=True)
class DynamicalSystem:
    """Self-contained specification of a dynamical system (ODE, SDE, or discrete map)."""

    name: str
    description: str
    mode: DynamicsMode
    dimension: int
    vector_field: VectorField
    default_bounds: tuple[tuple[float, float], ...]
    default_grid_shape: tuple[int, ...]
    default_subdivisions: tuple[int, ...]
    default_time_step: float = 0.05
    default_mapping_time: float = 1.0
    default_map_steps: int = 1
    diffusion_field: VectorField | None = None
    default_noise_intensity: float = 0.0
    default_monte_carlo_samples: int = 1
    axis_names: tuple[str, ...] = ()
    vector_field_soa: SoAKernel | None = None
    diffusion_field_soa: SoAKernel | None = None

    def resolved_axis_names(self) -> tuple[str, ...]:
        if len(self.axis_names) == self.dimension:
            return self.axis_names
        return tuple(f"$x_{index + 1}$" for index in range(self.dimension))


def _stack_columns(reference: Any, *columns: Any) -> Any:
    module_name = type(reference).__module__
    if module_name.startswith("torch"):
        import torch

        return torch.stack(columns, dim=-1)
    if module_name.startswith("cupy"):
        import cupy as cp

        return cp.stack(columns, axis=-1)
    return np.stack(columns, axis=-1)


def _backend_sign(values: Any) -> Any:
    module_name = type(values).__module__
    if module_name.startswith("torch"):
        import torch

        return torch.sign(values)
    if module_name.startswith("cupy"):
        import cupy as cp

        return cp.sign(values)
    return np.sign(values)


def _backend_abs(values: Any) -> Any:
    module_name = type(values).__module__
    if module_name.startswith("torch"):
        import torch

        return torch.abs(values)
    if module_name.startswith("cupy"):
        import cupy as cp

        return cp.abs(values)
    return np.abs(values)


def duffing_oscillator(
    amplitude: float = 2.5,
    omega: float = 1.04,
    damping: float = 0.32,
    linear_stiffness: float = 1.0,
    cubic_stiffness: float = 0.05,
    mass: float = 2.56,
) -> DynamicalSystem:
    """Forced Duffing oscillator (original ``V1_tode.m``)."""
    inv_mass = 1.0 / mass

    def vector_field(time: float, state: Any) -> Any:
        position = state[:, 0]
        velocity = state[:, 1]
        forcing = amplitude * math.cos(omega * time)
        acceleration = (
            forcing
            - damping * velocity
            - linear_stiffness * position
            - cubic_stiffness * position * position * position
        ) * inv_mass
        return _stack_columns(state, velocity, acceleration)

    def vector_field_soa(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        position = state_soa[0]
        velocity = state_soa[1]
        out_soa[0] = velocity
        forcing = amplitude * math.cos(omega * time)
        # Compute position^3 via multiplication rather than pow()
        acc = out_soa[1]
        np.multiply(position, position, out=acc)
        acc *= position
        acc *= -cubic_stiffness
        acc -= linear_stiffness * position
        acc -= damping * velocity
        acc += forcing
        acc *= inv_mass

    return DynamicalSystem(
        name="duffing",
        description="Forced Duffing oscillator (2D non-autonomous ODE)",
        mode="ode",
        dimension=2,
        vector_field=vector_field,
        vector_field_soa=vector_field_soa,
        default_bounds=((-10.0, 10.0), (-10.0, 10.0)),
        default_grid_shape=(60, 60),
        default_subdivisions=(3, 3),
        default_time_step=0.05,
        default_mapping_time=2.0 * math.pi / omega,
        axis_names=("$x$", "$\\dot{x}$"),
    )


def double_well_duffing(
    damping: float = 0.25,
    forcing_amplitude: float = 0.0,
    omega: float = 1.0,
) -> DynamicalSystem:
    """Damped double-well Duffing oscillator with attractors near ``(±1, 0)`` and saddle at ``(0, 0)``."""

    def vector_field(time: float, state: Any) -> Any:
        position = state[:, 0]
        velocity = state[:, 1]
        forcing = forcing_amplitude * math.cos(omega * time) if forcing_amplitude != 0.0 else 0.0
        acceleration = position - position * position * position - damping * velocity + forcing
        return _stack_columns(state, velocity, acceleration)

    def vector_field_soa(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        position = state_soa[0]
        velocity = state_soa[1]
        out_soa[0] = velocity
        acc = out_soa[1]
        np.multiply(position, position, out=acc)
        acc *= -position
        acc += position
        acc -= damping * velocity
        if forcing_amplitude != 0.0:
            acc += forcing_amplitude * math.cos(omega * time)

    return DynamicalSystem(
        name="double_well",
        description="Damped double-well Duffing oscillator (2D ODE with two attractors & saddle)",
        mode="ode",
        dimension=2,
        vector_field=vector_field,
        vector_field_soa=vector_field_soa,
        default_bounds=((-2.0, 2.0), (-2.0, 2.0)),
        default_grid_shape=(80, 80),
        default_subdivisions=(3, 3),
        default_time_step=0.05,
        default_mapping_time=1.0,
        axis_names=("$x$", "$\\dot{x}$"),
    )


def fractional_oscillator(
    damping: float = 0.5,
    forcing_amplitude: float = 0.25,
    omega: float = 1.0,
    stochastic: bool = False,
    diffusion_scale: float = math.sqrt(2.0 * 0.006),
) -> DynamicalSystem:
    """Nonlinear oscillator with quadratic damping and fractional stiffness (``V1_GPU_tode`` / ``V2_GPU_tode``)."""

    def vector_field(time: float, state: Any) -> Any:
        position = state[:, 0]
        velocity = state[:, 1]
        acceleration = (
            -damping * _backend_sign(velocity) * (velocity * velocity)
            + position
            - _backend_sign(position) * (_backend_abs(position) ** (4.0 / 3.0))
            + forcing_amplitude * math.cos(omega * time)
        )
        return _stack_columns(state, velocity, acceleration)

    def vector_field_soa(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        position = state_soa[0]
        velocity = state_soa[1]
        out_soa[0] = velocity
        forcing = forcing_amplitude * math.cos(omega * time)
        out_soa[1] = (
            -damping * np.abs(velocity) * velocity
            + position
            - np.sign(position) * (np.abs(position) ** (4.0 / 3.0))
            + forcing
        )

    def diffusion_field(time: float, state: Any) -> Any:
        zeros = state[:, 0] * 0.0
        return _stack_columns(state, zeros, zeros + diffusion_scale)

    def diffusion_field_soa(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        out_soa[0] = 0.0
        out_soa[1] = diffusion_scale

    if stochastic:
        return DynamicalSystem(
            name="fractional_sde",
            description="Stochastic fractional-stiffness nonlinear oscillator (2D SDE)",
            mode="sde",
            dimension=2,
            vector_field=vector_field,
            vector_field_soa=vector_field_soa,
            diffusion_field=diffusion_field,
            diffusion_field_soa=diffusion_field_soa,
            default_bounds=((-3.0, 3.0), (-3.0, 3.0)),
            default_grid_shape=(50, 50),
            default_subdivisions=(2, 2),
            default_time_step=0.02,
            default_mapping_time=0.5,
            default_noise_intensity=0.1,
            default_monte_carlo_samples=4,
            axis_names=("$x$", "$\\dot{x}$"),
        )

    return DynamicalSystem(
        name="fractional",
        description="Fractional-stiffness nonlinear oscillator (2D ODE)",
        mode="ode",
        dimension=2,
        vector_field=vector_field,
        vector_field_soa=vector_field_soa,
        default_bounds=((-3.0, 3.0), (-3.0, 3.0)),
        default_grid_shape=(60, 60),
        default_subdivisions=(3, 3),
        default_time_step=0.02,
        default_mapping_time=1.0,
        axis_names=("$x$", "$\\dot{x}$"),
    )


def van_der_pol(mu: float = 1.0) -> DynamicalSystem:
    """Van der Pol limit-cycle oscillator."""

    def vector_field(time: float, state: Any) -> Any:
        position = state[:, 0]
        velocity = state[:, 1]
        acceleration = mu * (1.0 - position * position) * velocity - position
        return _stack_columns(state, velocity, acceleration)

    def vector_field_soa(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        position = state_soa[0]
        velocity = state_soa[1]
        out_soa[0] = velocity
        acc = out_soa[1]
        np.multiply(position, position, out=acc)
        acc *= -1.0
        acc += 1.0
        acc *= mu
        acc *= velocity
        acc -= position

    return DynamicalSystem(
        name="van_der_pol",
        description="Van der Pol limit-cycle oscillator (2D ODE)",
        mode="ode",
        dimension=2,
        vector_field=vector_field,
        vector_field_soa=vector_field_soa,
        default_bounds=((-3.5, 3.5), (-3.5, 3.5)),
        default_grid_shape=(60, 60),
        default_subdivisions=(3, 3),
        default_time_step=0.05,
        default_mapping_time=1.0,
        axis_names=("$x$", "$\\dot{x}$"),
    )


def lorenz_system(
    sigma: float = 10.0,
    rho: float = 14.0,
    beta: float = 8.0 / 3.0,
) -> DynamicalSystem:
    """3D Lorenz system (original ``V1_tode.m``)."""

    def vector_field(time: float, state: Any) -> Any:
        x_val, y_val, z_val = state[:, 0], state[:, 1], state[:, 2]
        return _stack_columns(
            state,
            sigma * (y_val - x_val),
            x_val * (rho - z_val) - y_val,
            x_val * y_val - beta * z_val,
        )

    def vector_field_soa(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        x_val, y_val, z_val = state_soa[0], state_soa[1], state_soa[2]
        np.subtract(y_val, x_val, out=out_soa[0])
        out_soa[0] *= sigma
        np.subtract(rho, z_val, out=out_soa[1])
        out_soa[1] *= x_val
        out_soa[1] -= y_val
        np.multiply(x_val, y_val, out=out_soa[2])
        out_soa[2] -= beta * z_val

    return DynamicalSystem(
        name="lorenz",
        description="3D Lorenz chaotic system (3D ODE)",
        mode="ode",
        dimension=3,
        vector_field=vector_field,
        vector_field_soa=vector_field_soa,
        default_bounds=((-20.0, 20.0), (-25.0, 25.0), (0.0, 40.0)),
        default_grid_shape=(20, 20, 20),
        default_subdivisions=(2, 2, 2),
        default_time_step=0.01,
        default_mapping_time=0.2,
        axis_names=("$x$", "$y$", "$z$"),
    )


def henon_map(a: float = 1.2, b: float = 0.3) -> DynamicalSystem:
    """2D discrete Hénon map (default ``a=1.2, b=0.3`` has a closed chaotic attractor)."""

    def map_step(time: float, state: Any) -> Any:
        x_val = state[:, 0]
        y_val = state[:, 1]
        return _stack_columns(state, a - x_val * x_val + b * y_val, x_val)

    def map_step_soa(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        x_val = state_soa[0]
        y_val = state_soa[1]
        out_soa[1] = x_val
        np.multiply(x_val, x_val, out=out_soa[0])
        out_soa[0] *= -1.0
        out_soa[0] += a
        out_soa[0] += b * y_val

    return DynamicalSystem(
        name="henon",
        description="2D discrete Hénon map",
        mode="map",
        dimension=2,
        vector_field=map_step,
        vector_field_soa=map_step_soa,
        default_bounds=((-2.0, 2.0), (-2.0, 2.0)),
        default_grid_shape=(100, 100),
        default_subdivisions=(3, 3),
        default_time_step=1.0,
        default_mapping_time=1.0,
        default_map_steps=1,
        axis_names=("$x_n$", "$y_n$"),
    )


def bistable_1d(linear: float = 1.0, cubic: float = 1.0) -> DynamicalSystem:
    """1D bistable pitchfork system ``dx/dt = linear * x - cubic * x^3``."""

    def vector_field(time: float, state: Any) -> Any:
        x_val = state[:, 0]
        return _stack_columns(state, linear * x_val - cubic * x_val * x_val * x_val)

    def vector_field_soa(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        x_val = state_soa[0]
        dx = out_soa[0]
        np.multiply(x_val, x_val, out=dx)
        dx *= -cubic * x_val
        dx += linear * x_val

    return DynamicalSystem(
        name="bistable_1d",
        description="1D bistable pitchfork ODE dx/dt = x - x^3",
        mode="ode",
        dimension=1,
        vector_field=vector_field,
        vector_field_soa=vector_field_soa,
        default_bounds=((-2.0, 2.0),),
        default_grid_shape=(100,),
        default_subdivisions=(4,),
        default_time_step=0.02,
        default_mapping_time=0.5,
        axis_names=("$x$",),
    )


def additive_noise_on_last_axis(scale: float = 1.0) -> VectorField:
    """Additive diffusion applying constant white noise to the last state coordinate."""

    def diffusion(time: float, state: Any) -> Any:
        dimension = state.shape[1]
        columns = [state[:, 0] * 0.0 for _ in range(dimension - 1)]
        columns.append(state[:, 0] * 0.0 + scale)
        return _stack_columns(state, *columns)

    return diffusion


SYSTEM_REGISTRY: dict[str, Callable[[], DynamicalSystem]] = {
    "duffing": duffing_oscillator,
    "double_well": double_well_duffing,
    "fractional": lambda: fractional_oscillator(stochastic=False),
    "fractional_sde": lambda: fractional_oscillator(stochastic=True),
    "van_der_pol": van_der_pol,
    "lorenz": lorenz_system,
    "henon": henon_map,
    "bistable_1d": bistable_1d,
}


def get_system(name: str) -> DynamicalSystem:
    """Instantiate a built-in dynamical system by registry name."""
    if name not in SYSTEM_REGISTRY:
        available = ", ".join(sorted(SYSTEM_REGISTRY.keys()))
        raise KeyError(f"Unknown system {name!r}. Available presets: {available}.")
    return SYSTEM_REGISTRY[name]()
