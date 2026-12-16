"""High-performance ODE, SDE, and discrete-map numerical integrators.

Features:
- Low-storage, zero-allocation in-place Structure-of-Arrays (SoA) RK4/Heun/Euler
  and SRK4/Euler-Maruyama loops for maximum CPU cache & SIMD utilization.
- Exact step scheduling so integration always lands precisely at ``initial_time + mapping_time``.
- Seamless support for arbitrary user ``rhs(time, state)`` callables as well as
  optional GPU backends (``torch`` and ``cupy``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .dynamics import SoAKernel, VectorField

IntegrationMethod = Literal["rk4", "heun", "euler", "euler_maruyama", "srk4"]
ComputeBackend = Literal["numpy", "torch", "cupy"]


@dataclass(frozen=True)
class StepSchedule:
    """Exact fixed-step schedule ``(full_steps, remainder_dt)`` covering ``mapping_time``."""

    full_steps: int
    time_step: float
    remainder_dt: float

    @property
    def total_steps(self) -> int:
        return self.full_steps + (1 if self.remainder_dt > 0.0 else 0)


def compute_step_schedule(mapping_time: float, time_step: float) -> StepSchedule:
    """Compute exact step counts so total integration duration equals ``mapping_time``."""
    if mapping_time <= 0.0 or time_step <= 0.0:
        raise ValueError("mapping_time and time_step must both be strictly positive.")
    full_steps = int(math.floor(mapping_time / time_step + 1e-12))
    remainder = mapping_time - full_steps * time_step
    if remainder <= 1e-12 * max(1.0, mapping_time):
        remainder = 0.0
    if full_steps == 0 and remainder == 0.0:
        remainder = mapping_time
    return StepSchedule(full_steps=full_steps, time_step=time_step, remainder_dt=remainder)


def _wrap_vector_field_as_soa(vector_field: VectorField) -> SoAKernel:
    """Adapt a standard ``(N, d) -> (N, d)`` vector field to the in-place SoA interface."""

    def kernel(time: float, state_soa: np.ndarray, out_soa: np.ndarray) -> None:
        # state_soa.T is a zero-copy view of shape (N, d)
        derivative = np.asarray(vector_field(time, state_soa.T), dtype=np.float64)
        np.copyto(out_soa, derivative.T)

    return kernel


def _rk4_step_soa_inplace(
    state: np.ndarray,
    stage_state: np.ndarray,
    k_accum: np.ndarray,
    k_stage: np.ndarray,
    rhs_soa: SoAKernel,
    time: float,
    dt: float,
) -> None:
    """Zero-allocation low-storage 4th-order Runge-Kutta step in SoA layout."""
    half_dt = 0.5 * dt

    # Stage 1: k1
    rhs_soa(time, state, k_stage)
    np.copyto(k_accum, k_stage)

    # Stage 2: k2 at y + 0.5 * dt * k1
    np.multiply(k_stage, half_dt, out=stage_state)
    stage_state += state
    rhs_soa(time + half_dt, stage_state, k_stage)
    np.multiply(k_stage, half_dt, out=stage_state)
    stage_state += state
    k_accum += k_stage
    k_accum += k_stage

    # Stage 3: k3 at y + 0.5 * dt * k2
    rhs_soa(time + half_dt, stage_state, k_stage)
    np.multiply(k_stage, dt, out=stage_state)
    stage_state += state
    k_accum += k_stage
    k_accum += k_stage

    # Stage 4: k4 at y + dt * k3
    rhs_soa(time + dt, stage_state, k_stage)
    k_accum += k_stage

    # Final update: y += (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
    k_accum *= dt / 6.0
    state += k_accum


def _heun_step_soa_inplace(
    state: np.ndarray,
    stage_state: np.ndarray,
    k_accum: np.ndarray,
    k_stage: np.ndarray,
    rhs_soa: SoAKernel,
    time: float,
    dt: float,
) -> None:
    rhs_soa(time, state, k_accum)
    np.multiply(k_accum, dt, out=stage_state)
    stage_state += state
    rhs_soa(time + dt, stage_state, k_stage)
    k_accum += k_stage
    k_accum *= 0.5 * dt
    state += k_accum


def _euler_step_soa_inplace(
    state: np.ndarray,
    k_stage: np.ndarray,
    rhs_soa: SoAKernel,
    time: float,
    dt: float,
) -> None:
    rhs_soa(time, state, k_stage)
    k_stage *= dt
    state += k_stage


def integrate_ode_soa(
    initial_states_soa: np.ndarray,
    rhs: VectorField,
    initial_time: float,
    mapping_time: float,
    time_step: float,
    method: IntegrationMethod = "rk4",
    rhs_soa: SoAKernel | None = None,
    backend: ComputeBackend = "numpy",
) -> np.ndarray:
    """Integrate an ODE batch in SoA layout ``(dimension, M)`` (mutates a working copy)."""
    if backend != "numpy":
        result_aos = integrate_ode(
            initial_states=np.ascontiguousarray(initial_states_soa.T),
            rhs=rhs,
            initial_time=initial_time,
            mapping_time=mapping_time,
            time_step=time_step,
            method=method,
            backend=backend,
        )
        return np.ascontiguousarray(result_aos.T)

    state = np.array(initial_states_soa, dtype=np.float64, copy=True, order="C")
    kernel = rhs_soa if rhs_soa is not None else _wrap_vector_field_as_soa(rhs)
    schedule = compute_step_schedule(mapping_time, time_step)

    k_stage = np.empty_like(state)
    stage_state = np.empty_like(state) if method != "euler" else k_stage
    k_accum = np.empty_like(state) if method != "euler" else k_stage

    current_time = initial_time
    if method == "rk4":
        for _ in range(schedule.full_steps):
            _rk4_step_soa_inplace(state, stage_state, k_accum, k_stage, kernel, current_time, time_step)
            current_time += time_step
        if schedule.remainder_dt > 0.0:
            _rk4_step_soa_inplace(
                state, stage_state, k_accum, k_stage, kernel, current_time, schedule.remainder_dt
            )
    elif method == "heun":
        for _ in range(schedule.full_steps):
            _heun_step_soa_inplace(state, stage_state, k_accum, k_stage, kernel, current_time, time_step)
            current_time += time_step
        if schedule.remainder_dt > 0.0:
            _heun_step_soa_inplace(
                state, stage_state, k_accum, k_stage, kernel, current_time, schedule.remainder_dt
            )
    elif method == "euler":
        for _ in range(schedule.full_steps):
            _euler_step_soa_inplace(state, k_stage, kernel, current_time, time_step)
            current_time += time_step
        if schedule.remainder_dt > 0.0:
            _euler_step_soa_inplace(state, k_stage, kernel, current_time, schedule.remainder_dt)
    else:
        raise ValueError(f"Unsupported ODE integration method: {method!r}.")

    return state


def integrate_map_soa(
    initial_states_soa: np.ndarray,
    map_function: VectorField,
    initial_time: float = 0.0,
    map_steps: int = 1,
    map_soa: SoAKernel | None = None,
    backend: ComputeBackend = "numpy",
) -> np.ndarray:
    """Iterate a discrete map ``y_{k+1} = F(t_0 + k, y_k)`` in SoA layout."""
    if backend != "numpy":
        result_aos = integrate_map(
            initial_states=np.ascontiguousarray(initial_states_soa.T),
            map_function=map_function,
            initial_time=initial_time,
            map_steps=map_steps,
            backend=backend,
        )
        return np.ascontiguousarray(result_aos.T)

    state = np.array(initial_states_soa, dtype=np.float64, copy=True, order="C")
    next_state = np.empty_like(state)
    kernel = map_soa if map_soa is not None else _wrap_vector_field_as_soa(map_function)

    for step in range(map_steps):
        kernel(initial_time + float(step), state, next_state)
        state, next_state = next_state, state
    return state


def integrate_sde_soa(
    initial_states_soa: np.ndarray,
    drift: VectorField,
    diffusion: VectorField | None,
    initial_time: float,
    mapping_time: float,
    time_step: float,
    noise_intensity: float,
    method: IntegrationMethod = "srk4",
    rng: np.random.Generator | None = None,
    drift_soa: SoAKernel | None = None,
    diffusion_soa: SoAKernel | None = None,
    backend: ComputeBackend = "numpy",
) -> np.ndarray:
    """Integrate an SDE batch in SoA layout ``(dimension, M)`` using zero-allocation buffers."""
    if backend != "numpy":
        result_aos = integrate_sde(
            initial_states=np.ascontiguousarray(initial_states_soa.T),
            drift=drift,
            diffusion=diffusion,
            initial_time=initial_time,
            mapping_time=mapping_time,
            time_step=time_step,
            noise_intensity=noise_intensity,
            method=method,
            rng=rng,
            backend=backend,
        )
        return np.ascontiguousarray(result_aos.T)

    if noise_intensity == 0.0:
        ode_method: IntegrationMethod = "euler" if method == "euler_maruyama" else "rk4"
        return integrate_ode_soa(
            initial_states_soa=initial_states_soa,
            rhs=drift,
            initial_time=initial_time,
            mapping_time=mapping_time,
            time_step=time_step,
            method=ode_method,
            rhs_soa=drift_soa,
            backend="numpy",
        )

    if rng is None:
        rng = np.random.default_rng()

    state = np.array(initial_states_soa, dtype=np.float64, copy=True, order="C")
    drift_kernel = drift_soa if drift_soa is not None else _wrap_vector_field_as_soa(drift)
    diff_kernel = (
        diffusion_soa
        if diffusion_soa is not None
        else (_wrap_vector_field_as_soa(diffusion) if diffusion is not None else None)
    )
    schedule = compute_step_schedule(mapping_time, time_step)

    k_stage = np.empty_like(state)
    diff_buf = np.empty_like(state) if diff_kernel is not None else None
    noise_buf = np.empty_like(state)

    if method == "euler_maruyama":
        current_time = initial_time
        for step_index in range(schedule.total_steps):
            dt = time_step if step_index < schedule.full_steps else schedule.remainder_dt
            sqrt_2d_dt = math.sqrt(2.0 * noise_intensity * dt)
            rng.standard_normal(out=noise_buf)
            noise_buf *= sqrt_2d_dt
            drift_kernel(current_time, state, k_stage)
            k_stage *= dt
            if diff_kernel is not None and diff_buf is not None:
                diff_kernel(current_time, state, diff_buf)
                noise_buf *= diff_buf
            state += k_stage
            state += noise_buf
            current_time += dt
        return state

    if method == "srk4":
        stage_state = np.empty_like(state)
        k_accum = np.empty_like(state)
        current_time = initial_time

        def eval_stochastic_rhs(time_val: float, state_val: np.ndarray, out_val: np.ndarray) -> None:
            drift_kernel(time_val, state_val, out_val)
            if diff_kernel is not None and diff_buf is not None:
                diff_kernel(time_val, state_val, diff_buf)
                np.multiply(diff_buf, noise_buf, out=diff_buf)
                out_val += diff_buf
            else:
                out_val += noise_buf

        for step_index in range(schedule.total_steps):
            dt = time_step if step_index < schedule.full_steps else schedule.remainder_dt
            noise_scale = math.sqrt(2.0 * noise_intensity / dt)
            rng.standard_normal(out=noise_buf)
            noise_buf *= noise_scale
            _rk4_step_soa_inplace(
                state, stage_state, k_accum, k_stage, eval_stochastic_rhs, current_time, dt
            )
            current_time += dt
        return state

    raise ValueError(f"Unsupported SDE integration method: {method!r}.")


# --- Standard (N, dimension) public wrappers and optional GPU backends ---

def _to_gpu_tensor(array: np.ndarray, backend: ComputeBackend) -> tuple[Any, Any]:
    if backend == "torch":
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for backend='torch'. Install via `pip install torch`."
            ) from exc
        if torch.cuda.is_available():
            device, dtype = torch.device("cuda"), torch.float64
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device, dtype = torch.device("mps"), torch.float32
        else:
            device, dtype = torch.device("cpu"), torch.float64
        return torch.as_tensor(array, dtype=dtype, device=device).clone(), (torch, device, dtype)

    if backend == "cupy":
        try:
            import cupy as cp
        except ImportError as exc:
            raise ImportError(
                "CuPy is required for backend='cupy'. Install via `pip install cupy`."
            ) from exc
        return cp.asarray(array, dtype=cp.float64).copy(), cp

    raise ValueError(f"Unsupported GPU backend: {backend!r}.")


def _from_gpu_tensor(tensor: Any, backend: ComputeBackend) -> np.ndarray:
    if backend == "torch":
        return tensor.detach().cpu().numpy().astype(np.float64, copy=False)
    if backend == "cupy":
        return tensor.get().astype(np.float64, copy=False)
    raise ValueError(f"Unsupported GPU backend: {backend!r}.")


def integrate_ode(
    initial_states: np.ndarray,
    rhs: VectorField,
    initial_time: float,
    mapping_time: float,
    time_step: float,
    method: IntegrationMethod = "rk4",
    backend: ComputeBackend = "numpy",
) -> np.ndarray:
    """Integrate a batch of ODE trajectories ``(N, dimension)`` from ``initial_time`` over ``mapping_time``."""
    if backend == "numpy":
        soa = np.ascontiguousarray(np.asarray(initial_states, dtype=np.float64).T)
        result_soa = integrate_ode_soa(
            initial_states_soa=soa,
            rhs=rhs,
            initial_time=initial_time,
            mapping_time=mapping_time,
            time_step=time_step,
            method=method,
        )
        return np.ascontiguousarray(result_soa.T)

    state, _ = _to_gpu_tensor(initial_states, backend)
    schedule = compute_step_schedule(mapping_time, time_step)
    current_time = initial_time
    for step_index in range(schedule.total_steps):
        dt = time_step if step_index < schedule.full_steps else schedule.remainder_dt
        if method == "rk4":
            half_dt = 0.5 * dt
            k1 = rhs(current_time, state)
            k2 = rhs(current_time + half_dt, state + half_dt * k1)
            k3 = rhs(current_time + half_dt, state + half_dt * k2)
            k4 = rhs(current_time + dt, state + dt * k3)
            state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        elif method == "heun":
            k1 = rhs(current_time, state)
            k2 = rhs(current_time + dt, state + dt * k1)
            state = state + (0.5 * dt) * (k1 + k2)
        elif method == "euler":
            state = state + dt * rhs(current_time, state)
        else:
            raise ValueError(f"Unsupported ODE method: {method!r}.")
        current_time += dt
    return _from_gpu_tensor(state, backend)


def integrate_map(
    initial_states: np.ndarray,
    map_function: VectorField,
    initial_time: float = 0.0,
    map_steps: int = 1,
    backend: ComputeBackend = "numpy",
) -> np.ndarray:
    """Iterate a discrete map ``(N, dimension)`` for ``map_steps`` steps."""
    if backend == "numpy":
        soa = np.ascontiguousarray(np.asarray(initial_states, dtype=np.float64).T)
        result_soa = integrate_map_soa(
            initial_states_soa=soa,
            map_function=map_function,
            initial_time=initial_time,
            map_steps=map_steps,
        )
        return np.ascontiguousarray(result_soa.T)

    state, _ = _to_gpu_tensor(initial_states, backend)
    for step in range(map_steps):
        state = map_function(initial_time + float(step), state)
    return _from_gpu_tensor(state, backend)


def integrate_sde(
    initial_states: np.ndarray,
    drift: VectorField,
    diffusion: VectorField | None,
    initial_time: float,
    mapping_time: float,
    time_step: float,
    noise_intensity: float,
    method: IntegrationMethod = "srk4",
    rng: np.random.Generator | None = None,
    backend: ComputeBackend = "numpy",
) -> np.ndarray:
    """Integrate a batch of SDE trajectories ``(N, dimension)`` from ``initial_time`` over ``mapping_time``."""
    if backend == "numpy":
        soa = np.ascontiguousarray(np.asarray(initial_states, dtype=np.float64).T)
        result_soa = integrate_sde_soa(
            initial_states_soa=soa,
            drift=drift,
            diffusion=diffusion,
            initial_time=initial_time,
            mapping_time=mapping_time,
            time_step=time_step,
            noise_intensity=noise_intensity,
            method=method,
            rng=rng,
        )
        return np.ascontiguousarray(result_soa.T)

    state, context = _to_gpu_tensor(initial_states, backend)
    schedule = compute_step_schedule(mapping_time, time_step)
    current_time = initial_time

    def draw_normal() -> Any:
        if backend == "torch":
            torch, device, dtype = context
            return torch.randn(state.shape, device=device, dtype=dtype)
        cp = context
        return cp.random.standard_normal(state.shape, dtype=cp.float64)

    for step_index in range(schedule.total_steps):
        dt = time_step if step_index < schedule.full_steps else schedule.remainder_dt
        z = draw_normal()
        if method == "euler_maruyama":
            scale = math.sqrt(2.0 * noise_intensity * dt)
            g = diffusion(current_time, state) if diffusion is not None else 1.0
            state = state + drift(current_time, state) * dt + g * (scale * z)
        elif method == "srk4":
            scaled_z = math.sqrt(2.0 * noise_intensity / dt) * z
            half_dt = 0.5 * dt

            def eff_rhs(t_val: float, y_val: Any) -> Any:
                g = diffusion(t_val, y_val) if diffusion is not None else 1.0
                return drift(t_val, y_val) + g * scaled_z

            k1 = eff_rhs(current_time, state)
            k2 = eff_rhs(current_time + half_dt, state + half_dt * k1)
            k3 = eff_rhs(current_time + half_dt, state + half_dt * k2)
            k4 = eff_rhs(current_time + dt, state + dt * k3)
            state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            raise ValueError(f"Unsupported SDE method: {method!r}.")
        current_time += dt
    return _from_gpu_tensor(state, backend)
