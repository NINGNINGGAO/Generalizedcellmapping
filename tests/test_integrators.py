"""Unit tests for ODE, SDE, and discrete-map integrators."""

import math

import numpy as np
import pytest

from gcm.integrators import compute_step_schedule, integrate_map, integrate_ode, integrate_sde
from gcm.systems import henon_map


def test_compute_step_schedule_exact_time() -> None:
    n_full, rem = compute_step_schedule(0.05, 0.01)
    assert n_full == 5
    assert rem == 0.0

    n_full, rem = compute_step_schedule(0.055, 0.02)
    assert n_full == 2
    assert math.isclose(n_full * 0.02 + rem, 0.055, rel_tol=1e-12)


def test_rk4_fourth_order_accuracy_harmonic_oscillator() -> None:
    # dx1/dt = x2, dx2/dt = -x1 => x1(t) = cos(t), x2(t) = -sin(t)
    def harmonic(t: float, y: np.ndarray) -> np.ndarray:
        return np.column_stack([y[:, 1], -y[:, 0]])

    y0 = np.array([[1.0, 0.0], [0.0, 1.0]])
    tau = 2.0 * math.pi
    exact = y0.copy()

    err_coarse = np.max(np.abs(integrate_ode(y0, harmonic, 0.0, tau, step_size=0.1, method="rk4") - exact))
    err_fine = np.max(np.abs(integrate_ode(y0, harmonic, 0.0, tau, step_size=0.05, method="rk4") - exact))
    # Halving step size reduces RK4 error by ~2^4 = 16x
    assert err_fine < 1e-6
    assert err_coarse / err_fine > 14.0


def test_non_autonomous_ode_accuracy() -> None:
    # dy/dt = cos(t), y(0) = 0 => y(T) = sin(T)
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        return np.full_like(y, math.cos(t))

    y0 = np.zeros((3, 1))
    tau = 1.234
    y1 = integrate_ode(y0, rhs, t0=0.0, mapping_time=tau, step_size=0.05, method="rk4")
    np.testing.assert_allclose(y1, math.sin(tau), atol=1e-7)


def test_discrete_map_henon() -> None:
    y0 = np.array([[0.0, 0.0], [0.5, -0.2]])
    y1 = integrate_map(y0, henon_map(a=1.4, b=0.3), steps=1)
    expected = np.array([[1.4, 0.0], [1.4 - 0.25 - 0.06, 0.5]])
    np.testing.assert_allclose(y1, expected, atol=1e-12)


@pytest.mark.parametrize("method", ["euler_maruyama", "srk4"])
def test_sde_pure_brownian_variance(method: str) -> None:
    # dy = sqrt(2 D) dW => Var(y(T)) = 2 * D * T
    def zero_drift(t: float, y: np.ndarray) -> np.ndarray:
        return np.zeros_like(y)

    n_samples = 20_000
    y0 = np.zeros((n_samples, 1))
    tau = 0.5
    D = 0.3
    rng = np.random.default_rng(123)
    y_end = integrate_sde(
        y0,
        drift=zero_drift,
        diffusion=None,
        t0=0.0,
        mapping_time=tau,
        step_size=0.05,
        noise_intensity=D,
        method=method,
        rng=rng,
    )
    assert abs(float(np.mean(y_end))) < 0.03
    expected_var = 2.0 * D * tau
    assert abs(float(np.var(y_end)) - expected_var) < 0.03
