"""Unit and integration tests for MappingConfig and CellMapping construction."""

from pathlib import Path

import numpy as np
import pytest

from gcm import CellMapping, MappingConfig, bistable_1d, double_well_duffing, fractional_oscillator


def test_mapping_config_validation_and_broadcasting() -> None:
    cfg = MappingConfig(
        bounds=[-1.0, 1.0, -2.0, 2.0],
        grid_shape=20,
        subdivisions=3,
        mode="ode",
        time_step=0.01,
        mapping_time=0.05,
    )
    assert cfg.dimension == 2
    assert cfg.grid_shape == (20, 20)
    assert cfg.subdivisions == (3, 3)
    assert cfg.integrator == "rk4"
    assert cfg.integration_steps == 5

    with pytest.raises(ValueError, match="grid_shape"):
        MappingConfig(bounds=[(-1, 1), (-1, 1)], grid_shape=(10, 10, 10))
    with pytest.raises(ValueError, match="strictly less"):
        MappingConfig(bounds=[(1.0, 1.0)], grid_shape=10)
    with pytest.raises(ValueError, match="noise_intensity"):
        MappingConfig(bounds=[(-1, 1)], grid_shape=10, mode="ode", noise_intensity=0.1)
    with pytest.raises(ValueError, match="monte_carlo_samples"):
        MappingConfig(bounds=[(-1, 1)], grid_shape=10, mode="ode", monte_carlo_samples=3)
    with pytest.raises(ValueError, match="invalid for mode='ode'"):
        MappingConfig(bounds=[(-1, 1)], grid_shape=10, mode="ode", integrator="euler_maruyama")
    with pytest.raises(ValueError, match="invalid for mode='sde'"):
        MappingConfig(bounds=[(-1, 1)], grid_shape=10, mode="sde", integrator="rk4")


def test_cell_mapping_row_stochastic_and_batch_worker_invariant() -> None:
    system = double_well_duffing()
    model_single = CellMapping.from_ode(
        system, grid_shape=20, subdivisions=2, mapping_time=0.5, time_step=0.05, batch_size=400
    )
    model_chunked = CellMapping.from_ode(
        system,
        grid_shape=20,
        subdivisions=2,
        mapping_time=0.5,
        time_step=0.05,
        batch_size=37,
        n_workers=4,
    )

    p1 = model_single.transition_matrix
    p2 = model_chunked.transition_matrix
    assert p1.shape == (401, 401)
    np.testing.assert_allclose(np.asarray(p1.sum(axis=1)).ravel(), 1.0, atol=1e-12)
    assert p1[400, 400] == 1.0
    assert p1[400].nnz == 1
    assert (p1 - p2).nnz == 0
    assert model_single.adjacency_matrix.nnz == p1.nnz


def test_raw_callable_ode_constructor() -> None:
    def linear_decay(time: float, state: np.ndarray) -> np.ndarray:
        return -state

    model = CellMapping.from_ode(
        linear_decay,
        bounds=[(-2.0, 2.0)],
        grid_shape=21,
        subdivisions=2,
        mapping_time=0.5,
        time_step=0.05,
    )
    topology = model.analyze_topology()
    assert topology.num_attractors == 1
    # Origin cell (index 10) is the unique attractor
    np.testing.assert_array_equal(topology.attractors[0], [10])


def test_sde_reproducibility_with_seed_and_workers() -> None:
    system = fractional_oscillator(stochastic=True)
    model_a = CellMapping.from_sde(
        system, grid_shape=12, subdivisions=2, mapping_time=0.2, monte_carlo_samples=3,
        batch_size=30, n_workers=2, seed=99
    )
    model_b = CellMapping.from_sde(
        system, grid_shape=12, subdivisions=2, mapping_time=0.2, monte_carlo_samples=3,
        batch_size=30, n_workers=2, seed=99
    )
    assert (model_a.transition_matrix - model_b.transition_matrix).nnz == 0
    np.testing.assert_allclose(
        np.asarray(model_a.transition_matrix.sum(axis=1)).ravel(), 1.0, atol=1e-12
    )


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    model = CellMapping.from_ode(bistable_1d(), grid_shape=30, subdivisions=3, mapping_time=0.4)
    prefix = tmp_path / "bistable_model"
    matrix_path, meta_path = model.save(prefix)
    assert matrix_path.exists() and meta_path.exists()

    loaded = CellMapping.load(prefix)
    assert loaded.num_cells == model.num_cells
    assert loaded.axis_names == model.axis_names
    assert (loaded.transition_matrix - model.transition_matrix).nnz == 0
    assert (loaded.adjacency_matrix - model.adjacency_matrix).nnz == 0
