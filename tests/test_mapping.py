"""Unit & integration tests for GCMBuilder transition matrix construction."""

from pathlib import Path

import numpy as np

from gcm.config import GCMConfig
from gcm.mapping import GCMResult, build_gcm
from gcm.systems import bistable_1d, double_well_duffing, fractional_oscillator, fractional_oscillator_diffusion


def test_ode_transition_matrix_is_row_stochastic_and_batch_invariant() -> None:
    cfg_single = GCMConfig(
        large_cell_size=(20, 20),
        small_cell_size=(2, 2),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="ode",
        step_size=0.05,
        mapping_time=0.5,
        batch_size=400,
    )
    cfg_chunked = GCMConfig(
        large_cell_size=(20, 20),
        small_cell_size=(2, 2),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="ode",
        step_size=0.05,
        mapping_time=0.5,
        batch_size=37,
        n_workers=2,
    )

    rhs = double_well_duffing()
    res1 = build_gcm(cfg_single, rhs)
    res2 = build_gcm(cfg_chunked, rhs)

    P1 = res1.transition_matrix
    P2 = res2.transition_matrix
    assert P1.shape == (401, 401)
    # Every row must sum to 1.0
    row_sums = np.asarray(P1.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)
    # Sink cell is absorbing
    assert P1[400, 400] == 1.0
    assert P1[400].nnz == 1
    # Chunking and multithreading must produce bitwise-identical matrices
    diff = (P1 - P2).nnz
    assert diff == 0
    # Adjacency matrix matches nonzero pattern of P
    assert res1.adjacency_matrix.nnz == P1.nnz
    assert np.all(res1.adjacency_matrix.data == 1)


def test_sde_reproducibility_with_seed() -> None:
    cfg = GCMConfig(
        large_cell_size=(12, 12),
        small_cell_size=(2, 2),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="sde",
        step_size=0.05,
        mapping_time=0.2,
        noise_intensity=0.1,
        monte_carlo_simulations=3,
        batch_size=30,
        n_workers=2,
        seed=99,
    )
    res_a = build_gcm(cfg, fractional_oscillator(), fractional_oscillator_diffusion())
    res_b = build_gcm(cfg, fractional_oscillator(), fractional_oscillator_diffusion())

    assert (res_a.transition_matrix - res_b.transition_matrix).nnz == 0
    row_sums = np.asarray(res_a.transition_matrix.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    cfg = GCMConfig(
        large_cell_size=(30,),
        small_cell_size=(3,),
        state_space=[(-2.0, 2.0)],
        mode="ode",
        step_size=0.02,
        mapping_time=0.4,
    )
    res = build_gcm(cfg, bistable_1d())
    prefix = tmp_path / "bistable_saved"
    npz_path, meta_path = res.save(prefix)
    assert npz_path.exists() and meta_path.exists()

    loaded = GCMResult.load(prefix)
    assert loaded.num_cells == res.num_cells
    assert (loaded.transition_matrix - res.transition_matrix).nnz == 0
    assert (loaded.adjacency_matrix - res.adjacency_matrix).nnz == 0
