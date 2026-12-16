"""Unit tests for GCMConfig validation and derived parameters."""

import pytest

from gcm.config import GCMConfig


def test_valid_ode_config_and_flat_state_space() -> None:
    cfg = GCMConfig(
        large_cell_size=[10, 20],
        small_cell_size=[2, 3],
        state_space=[-1.0, 1.0, -2.0, 2.0],
        mode="ode",
        t0=0.0,
        step_size=0.01,
        mapping_time=0.05,
    )
    assert cfg.dimension == 2
    assert cfg.num_cells == 200
    assert cfg.num_subcells == 6
    assert cfg.samples_per_cell == 6
    assert cfg.bounds == ((-1.0, 1.0), (-2.0, 2.0))
    assert cfg.resolved_integrator == "rk4"
    assert cfg.integration_steps == 5
    assert 1 <= cfg.effective_batch_size <= 200


def test_valid_sde_config_defaults() -> None:
    cfg = GCMConfig(
        large_cell_size=(10, 10),
        small_cell_size=(2, 2),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="sde",
        noise_intensity=0.2,
        monte_carlo_simulations=5,
    )
    assert cfg.resolved_integrator == "srk4"
    assert cfg.samples_per_cell == 20


def test_invalid_configs_raise() -> None:
    # Mismatched small_cell_size length
    with pytest.raises(ValueError, match="small_cell_size"):
        GCMConfig([10, 10], [2], [(-1, 1), (-1, 1)])

    # Invalid bounds (lo >= hi)
    with pytest.raises(ValueError, match="strictly less"):
        GCMConfig([10], [2], [(1.0, 1.0)])

    # Deterministic ODE with nonzero noise or MC > 1
    with pytest.raises(ValueError, match="noise_intensity"):
        GCMConfig([10], [2], [(-1, 1)], mode="ode", noise_intensity=0.1)

    with pytest.raises(ValueError, match="monte_carlo_simulations"):
        GCMConfig([10], [2], [(-1, 1)], mode="ode", monte_carlo_simulations=3)

    # Invalid integrator for mode
    with pytest.raises(ValueError, match="not valid for mode='ode'"):
        GCMConfig([10], [2], [(-1, 1)], mode="ode", integrator="euler_maruyama")

    with pytest.raises(ValueError, match="not valid for mode='sde'"):
        GCMConfig([10], [2], [(-1, 1)], mode="sde", integrator="rk4")

    # Non-positive step size
    with pytest.raises(ValueError, match="step_size"):
        GCMConfig([10], [2], [(-1, 1)], step_size=0.0)
