"""Unit tests for ODE, SDE, and discrete-map numerical integrators."""

import math

import numpy as np
import pytest

from gcm.dynamics import double_well_duffing, henon_map
from gcm.integrators import (
    compute_step_schedule,
    integrate_map,
    integrate_ode,
    integrate_ode_soa,
    integrate_sde,
)


def test_compute_step_schedule_exact_duration() -> None:
    schedule = compute_step_schedule(0.05, 0.01)
    assert schedule.full_steps == 5
    assert schedule.remainder_dt == 0.0
    assert schedule.total_steps == 5

    schedule_rem = compute_step_schedule(0.055, 0.02)
    assert schedule_rem.full_steps == 2
    assert schedule_rem.total_steps == 3
    assert math.isclose(
        schedule_rem.full_steps * 0.02 + schedule_rem.remainder_dt, 0.055, rel_tol=1e-12
    )


def test_rk4_fourth_order_convergence_harmonic_oscillator() -> None:
    def harmonic(time: float, state: np.ndarray) -> np.ndarray:
        return np.column_stack([state[:, 1], -state[:, 0]])

    y0 = np.array([[1.0, 0.0], [0.0, 1.0]])
    period = 2.0 * math.pi

    err_coarse = np.max(np.abs(integrate_ode(y0, harmonic, 0.0, period, 0.1, method="rk4") - y0))
    err_fine = np.max(np.abs(integrate_ode(y0, harmonic, 0.0, period, 0.05, method="rk4") - y0))
    assert err_fine < 1e-6
    assert err_coarse / err_fine > 14.0


def test_soa_kernel_matches_standard_vector_field() -> None:
    system = double_well_duffing(damping=0.3, forcing_amplitude=0.2, omega=1.1)
    rng = np.random.default_rng(7)
    y0 = rng.uniform(-1.5, 1.5, size=(64, 2))

    res_generic = integrate_ode(y0, system.vector_field, 0.0, 0.5, 0.05, method="rk4")
    res_soa = integrate_ode_soa(
        np.ascontiguousarray(y0.T),
        rhs=system.vector_field,
        initial_time=0.0,
        mapping_time=0.5,
        time_step=0.05,
        method="rk4",
        rhs_soa=system.vector_field_soa,
    ).T
    np.testing.assert_allclose(res_soa, res_generic, atol=1e-13)


def test_discrete_map_henon() -> None:
    system = henon_map(a=1.4, b=0.3)
    y0 = np.array([[0.0, 0.0], [0.5, -0.2]])
    y1 = integrate_map(y0, system.vector_field, map_steps=1)
    expected = np.array([[1.4, 0.0], [1.4 - 0.25 - 0.06, 0.5]])
    np.testing.assert_allclose(y1, expected, atol=1e-12)


@pytest.mark.parametrize("method", ["euler_maruyama", "srk4"])
def test_sde_pure_brownian_variance(method: str) -> None:
    def zero_drift(time: float, state: np.ndarray) -> np.ndarray:
        return np.zeros_like(state)

    y0 = np.zeros((20_000, 1))
    duration = 0.5
    noise_intensity = 0.3
    rng = np.random.default_rng(123)
    y_end = integrate_sde(
        initial_states=y0,
        drift=zero_drift,
        diffusion=None,
        initial_time=0.0,
        mapping_time=duration,
        time_step=0.05,
        noise_intensity=noise_intensity,
        method=method,
        rng=rng,
    )
    assert abs(float(np.mean(y_end))) < 0.03
    assert abs(float(np.var(y_end)) - 2.0 * noise_intensity * duration) < 0.03
