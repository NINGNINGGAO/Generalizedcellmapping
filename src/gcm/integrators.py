"""Vectorized ODE, SDE, and discrete-map integrators with optional GPU backends.

Replaces MATLAB's ``V1_mapping.m``, ``V2_mappingtest.m``, ``V1_GPU_mapping.m``,
and ``V2_GPU_mappingtest.m`` while fixing the off-by-one step-count bug in ``0:h:OSS``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import BackendType, IntegratorType
from .systems import DiffusionField, VectorField


def compute_step_schedule(mapping_time: float, step_size: float) -> tuple[int, float]:
    """Compute ``(n_full_steps, remainder_dt)`` so total elapsed time equals ``mapping_time``."""
    if mapping_time <= 0 or step_size <= 0:
        raise ValueError("mapping_time and step_size must both be positive.")
    n_full = int(math.floor(mapping_time / step_size + 1e-12))
    rem = mapping_time - n_full * step_size
    if rem <= 1e-12 * max(1.0, mapping_time):
        rem = 0.0
    if n_full == 0 and rem == 0.0:
        rem = mapping_time
    return n_full, rem


def _to_backend(y0: np.ndarray, backend: BackendType) -> tuple[Any, Any]:
    """Convert NumPy array to requested backend tensor and return ``(tensor, device_info)``."""
    if backend == "numpy":
        return np.array(y0, dtype=np.float64, copy=True), None
    if backend == "torch":
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for backend='torch'. Install with `pip install torch`."
            ) from exc
        if torch.cuda.is_available():
            device = torch.device("cuda")
            dtype = torch.float64
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
            dtype = torch.float32  # Apple MPS does not support float64
        else:
            device = torch.device("cpu")
            dtype = torch.float64
        return torch.as_tensor(y0, dtype=dtype, device=device).clone(), (torch, device, dtype)
    if backend == "cupy":
        try:
            import cupy as cp
        except ImportError as exc:
            raise ImportError(
                "CuPy is required for backend='cupy'. Install with `pip install cupy`."
            ) from exc
        return cp.asarray(y0, dtype=cp.float64).copy(), cp
    raise ValueError(f"Unsupported backend: {backend!r}")


def _to_numpy(arr: Any, backend: BackendType) -> np.ndarray:
    if backend == "numpy":
        return np.asarray(arr, dtype=np.float64)
    if backend == "torch":
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    if backend == "cupy":
        return arr.get().astype(np.float64, copy=False)
    raise ValueError(f"Unsupported backend: {backend!r}")


def _ode_step(y: Any, rhs: VectorField, t: float, dt: float, method: IntegratorType) -> Any:
    if method == "rk4":
        half_dt = 0.5 * dt
        k1 = rhs(t, y)
        k2 = rhs(t + half_dt, y + half_dt * k1)
        k3 = rhs(t + half_dt, y + half_dt * k2)
        k4 = rhs(t + dt, y + dt * k3)
        return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if method == "heun":
        k1 = rhs(t, y)
        k2 = rhs(t + dt, y + dt * k1)
        return y + (0.5 * dt) * (k1 + k2)
    if method == "euler":
        return y + dt * rhs(t, y)
    raise ValueError(f"Unsupported ODE integrator: {method!r}")


def integrate_ode(
    y0: np.ndarray,
    rhs: VectorField,
    t0: float,
    mapping_time: float,
    step_size: float,
    method: IntegratorType = "rk4",
    backend: BackendType = "numpy",
) -> np.ndarray:
    """Integrate a batch of ODE trajectories from ``t0`` to ``t0 + mapping_time``."""
    y, _ = _to_backend(y0, backend)
    n_full, rem = compute_step_schedule(mapping_time, step_size)
    t = t0
    for _ in range(n_full):
        y = _ode_step(y, rhs, t, step_size, method)
        t += step_size
    if rem > 0.0:
        y = _ode_step(y, rhs, t, rem, method)
    return _to_numpy(y, backend)


def integrate_map(
    y0: np.ndarray,
    map_fn: VectorField,
    t0: float = 0.0,
    steps: int = 1,
    backend: BackendType = "numpy",
) -> np.ndarray:
    """Iterate a discrete-time map ``y_{k+1} = map_fn(t0 + k, y_k)`` for ``steps`` steps."""
    y, _ = _to_backend(y0, backend)
    for k in range(steps):
        y = map_fn(t0 + float(k), y)
    return _to_numpy(y, backend)


def _sample_standard_normal(
    shape: tuple[int, ...],
    backend: BackendType,
    ctx: Any,
    rng: np.random.Generator,
) -> Any:
    if backend == "numpy":
        return rng.standard_normal(shape)
    if backend == "torch":
        torch, device, dtype = ctx
        return torch.randn(shape, device=device, dtype=dtype)
    if backend == "cupy":
        cp = ctx
        return cp.random.standard_normal(shape, dtype=cp.float64)
    raise ValueError(f"Unsupported backend: {backend!r}")


def _sde_step(
    y: Any,
    drift: VectorField,
    diffusion: DiffusionField | None,
    t: float,
    dt: float,
    noise_intensity: float,
    method: IntegratorType,
    backend: BackendType,
    ctx: Any,
    rng: np.random.Generator,
) -> Any:
    if noise_intensity == 0.0:
        ode_method: IntegratorType = "euler" if method == "euler_maruyama" else "rk4"
        return _ode_step(y, drift, t, dt, ode_method)

    z = _sample_standard_normal(tuple(y.shape), backend, ctx, rng)

    if method == "euler_maruyama":
        sqrt_2d_dt = math.sqrt(2.0 * noise_intensity * dt)
        g = diffusion(t, y) if diffusion is not None else 1.0
        return y + drift(t, y) * dt + g * (sqrt_2d_dt * z)

    if method == "srk4":
        # Stochastic RK4 with constant Gaussian increment over the step (matches V2_mappingtest.m)
        noise_scale = math.sqrt(2.0 * noise_intensity / dt)
        scaled_z = noise_scale * z
        half_dt = 0.5 * dt

        if diffusion is None:
            k1 = drift(t, y) + scaled_z
            k2 = drift(t + half_dt, y + half_dt * k1) + scaled_z
            k3 = drift(t + half_dt, y + half_dt * k2) + scaled_z
            k4 = drift(t + dt, y + dt * k3) + scaled_z
        else:
            k1 = drift(t, y) + diffusion(t, y) * scaled_z
            y2 = y + half_dt * k1
            k2 = drift(t + half_dt, y2) + diffusion(t + half_dt, y2) * scaled_z
            y3 = y + half_dt * k2
            k3 = drift(t + half_dt, y3) + diffusion(t + half_dt, y3) * scaled_z
            y4 = y + dt * k3
            k4 = drift(t + dt, y4) + diffusion(t + dt, y4) * scaled_z
        return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    raise ValueError(f"Unsupported SDE integrator: {method!r}")


def integrate_sde(
    y0: np.ndarray,
    drift: VectorField,
    diffusion: DiffusionField | None,
    t0: float,
    mapping_time: float,
    step_size: float,
    noise_intensity: float,
    method: IntegratorType = "srk4",
    rng: np.random.Generator | None = None,
    backend: BackendType = "numpy",
) -> np.ndarray:
    """Integrate a batch of SDE trajectories from ``t0`` to ``t0 + mapping_time``."""
    if rng is None:
        rng = np.random.default_rng()
    y, ctx = _to_backend(y0, backend)
    n_full, rem = compute_step_schedule(mapping_time, step_size)
    t = t0
    for _ in range(n_full):
        y = _sde_step(y, drift, diffusion, t, step_size, noise_intensity, method, backend, ctx, rng)
        t += step_size
    if rem > 0.0:
        y = _sde_step(y, drift, diffusion, t, rem, noise_intensity, method, backend, ctx, rng)
    return _to_numpy(y, backend)
