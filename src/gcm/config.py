"""Configuration dataclasses and strict parameter validation for Generalized Cell Mapping."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

ModeType = Literal["ode", "sde", "map"]
IntegratorType = Literal["rk4", "heun", "euler", "euler_maruyama", "srk4"]
NanPolicyType = Literal["sink", "raise"]
BackendType = Literal["numpy", "torch", "cupy"]


def _normalize_state_space(
    state_space: Sequence[tuple[float, float]] | Sequence[float] | np.ndarray,
    dimension: int,
) -> tuple[tuple[float, float], ...]:
    """Normalize state_space from either [(lo, hi), ...] or flat [lo0, hi0, ...]."""
    arr = np.asarray(state_space, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != 2 * dimension:
            raise ValueError(
                f"Flat state_space must have length 2 * dimension ({2 * dimension}), "
                f"got {arr.size}."
            )
        arr = arr.reshape(dimension, 2)
    elif arr.ndim == 2:
        if arr.shape != (dimension, 2):
            raise ValueError(
                f"2D state_space must have shape ({dimension}, 2), got {arr.shape}."
            )
    else:
        raise ValueError(f"state_space must be 1D or 2D, got {arr.ndim}D.")

    if not np.all(np.isfinite(arr)):
        raise ValueError("All bounds in state_space must be finite numbers.")

    bounds: list[tuple[float, float]] = []
    for i in range(dimension):
        lo, hi = float(arr[i, 0]), float(arr[i, 1])
        if lo >= hi:
            raise ValueError(
                f"Dimension {i} lower bound ({lo}) must be strictly less than upper bound ({hi})."
            )
        bounds.append((lo, hi))
    return tuple(bounds)


@dataclass
class GCMConfig:
    """Configuration for Generalized Cell Mapping construction.

    Replaces MATLAB's ``main.m``, ``para.m``, ``JD.m``, and
    ``ParameterSettingAssertionFunction.m`` with strict validation and sensible defaults.
    """

    large_cell_size: Sequence[int]
    small_cell_size: Sequence[int]
    state_space: Sequence[tuple[float, float]] | Sequence[float] | np.ndarray
    mode: ModeType = "ode"
    t0: float = 0.0
    step_size: float = 0.01
    mapping_time: float = 0.05
    map_steps: int = 1
    noise_intensity: float = 0.0
    monte_carlo_simulations: int = 1
    integrator: IntegratorType | None = None
    memory_budget: int = 1_000_000
    batch_size: int | None = None
    nan_policy: NanPolicyType = "sink"
    n_workers: int = 1
    backend: BackendType = "numpy"
    seed: int | None = None

    # Normalized fields populated in __post_init__
    large_cell_tuple: tuple[int, ...] = field(init=False)
    small_cell_tuple: tuple[int, ...] = field(init=False)
    bounds: tuple[tuple[float, float], ...] = field(init=False)
    resolved_integrator: IntegratorType = field(init=False)

    def __post_init__(self) -> None:
        self.large_cell_tuple = tuple(int(x) for x in self.large_cell_size)
        self.small_cell_tuple = tuple(int(x) for x in self.small_cell_size)

        dim = len(self.large_cell_tuple)
        if dim == 0:
            raise ValueError("large_cell_size must have at least one dimension.")
        if len(self.small_cell_tuple) != dim:
            raise ValueError(
                f"small_cell_size length ({len(self.small_cell_tuple)}) must match "
                f"large_cell_size length ({dim})."
            )
        if any(n <= 0 for n in self.large_cell_tuple):
            raise ValueError(f"All large_cell_size entries must be > 0, got {self.large_cell_tuple}.")
        if any(s <= 0 for s in self.small_cell_tuple):
            raise ValueError(f"All small_cell_size entries must be > 0, got {self.small_cell_tuple}.")

        self.bounds = _normalize_state_space(self.state_space, dim)

        if self.mode not in ("ode", "sde", "map"):
            raise ValueError(f"mode must be 'ode', 'sde', or 'map', got {self.mode!r}.")

        if not math.isfinite(self.t0):
            raise ValueError(f"t0 must be finite, got {self.t0}.")

        if self.mode in ("ode", "sde"):
            if not math.isfinite(self.step_size) or self.step_size <= 0:
                raise ValueError(f"step_size must be > 0, got {self.step_size}.")
            if not math.isfinite(self.mapping_time) or self.mapping_time <= 0:
                raise ValueError(f"mapping_time must be > 0, got {self.mapping_time}.")
        else:
            if self.map_steps <= 0:
                raise ValueError(f"map_steps must be >= 1 for discrete maps, got {self.map_steps}.")

        if not math.isfinite(self.noise_intensity) or self.noise_intensity < 0:
            raise ValueError(f"noise_intensity must be >= 0, got {self.noise_intensity}.")
        if self.monte_carlo_simulations <= 0:
            raise ValueError(
                f"monte_carlo_simulations must be >= 1, got {self.monte_carlo_simulations}."
            )

        if self.mode == "ode":
            if self.noise_intensity != 0.0:
                raise ValueError(
                    "Deterministic 'ode' mode requires noise_intensity == 0.0; "
                    "use mode='sde' for stochastic systems."
                )
            if self.monte_carlo_simulations != 1:
                raise ValueError(
                    "Deterministic 'ode' mode requires monte_carlo_simulations == 1."
                )

        if self.integrator is None:
            self.resolved_integrator = "srk4" if self.mode == "sde" else "rk4"
        else:
            valid_ode = {"rk4", "heun", "euler"}
            valid_sde = {"euler_maruyama", "srk4"}
            if self.mode == "ode" and self.integrator not in valid_ode:
                raise ValueError(
                    f"Integrator {self.integrator!r} is not valid for mode='ode'. "
                    f"Choose from {sorted(valid_ode)}."
                )
            if self.mode == "sde" and self.integrator not in valid_sde:
                raise ValueError(
                    f"Integrator {self.integrator!r} is not valid for mode='sde'. "
                    f"Choose from {sorted(valid_sde)}."
                )
            self.resolved_integrator = self.integrator

        if self.memory_budget <= 0:
            raise ValueError(f"memory_budget must be > 0, got {self.memory_budget}.")
        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0 when specified, got {self.batch_size}.")
        if self.nan_policy not in ("sink", "raise"):
            raise ValueError(f"nan_policy must be 'sink' or 'raise', got {self.nan_policy!r}.")
        if self.n_workers <= 0:
            raise ValueError(f"n_workers must be >= 1, got {self.n_workers}.")
        if self.backend not in ("numpy", "torch", "cupy"):
            raise ValueError(f"backend must be 'numpy', 'torch', or 'cupy', got {self.backend!r}.")

    @property
    def dimension(self) -> int:
        return len(self.large_cell_tuple)

    @property
    def num_cells(self) -> int:
        return math.prod(self.large_cell_tuple)

    @property
    def num_subcells(self) -> int:
        return math.prod(self.small_cell_tuple)

    @property
    def samples_per_cell(self) -> int:
        return self.num_subcells * self.monte_carlo_simulations

    @property
    def integration_steps(self) -> int:
        if self.mode == "map":
            return self.map_steps
        return max(1, int(math.ceil(self.mapping_time / self.step_size - 1e-12)))

    @property
    def effective_batch_size(self) -> int:
        """Number of large cells processed per vectorized batch."""
        if self.batch_size is not None:
            return min(self.batch_size, self.num_cells)
        denom = self.samples_per_cell * max(1, self.integration_steps)
        computed = max(1, self.memory_budget // denom)
        return min(computed, self.num_cells)
