"""Unit tests for quantitative Markov evolution, marginals, and absorption probabilities."""

import numpy as np

from gcm.config import GCMConfig
from gcm.mapping import build_gcm
from gcm.qualitative import analyze_qualitative
from gcm.quantitative import (
    absorption_probabilities,
    compute_marginals,
    evolve_distribution,
    marginal_pdf,
)
from gcm.systems import bistable_1d, double_well_duffing


def test_evolve_distribution_conservation_and_convergence() -> None:
    cfg = GCMConfig(
        large_cell_size=(40,),
        small_cell_size=(3,),
        state_space=[(-2.0, 2.0)],
        mode="ode",
        step_size=0.02,
        mapping_time=0.4,
    )
    res = build_gcm(cfg, bistable_1d())
    quant = evolve_distribution(res.transition_matrix, steps=200, tol=1e-10)

    assert quant.converged
    assert np.isclose(np.sum(quant.distribution), 1.0, atol=1e-12)
    assert quant.interior_probability > 0.99
    assert quant.sink_probability < 0.01

    # Initial cells concentrated on right half (x > 0) should concentrate at +1 attractor
    right_cells = np.arange(25, 38)
    quant_right = evolve_distribution(res.transition_matrix, steps=100, initial_cells=right_cells)
    x_centers = res.cell_space.axis_centers(0)
    mean_x = float(np.sum(quant_right.interior_distribution * x_centers) / quant_right.interior_probability)
    assert abs(mean_x - 1.0) < 0.1


def test_marginals_1d_and_2d_sum_consistently() -> None:
    cfg = GCMConfig(
        large_cell_size=(20, 24),
        small_cell_size=(2, 2),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="ode",
        step_size=0.05,
        mapping_time=0.5,
    )
    res = build_gcm(cfg, double_well_duffing())
    quant = evolve_distribution(res.transition_matrix, steps=30)

    m1 = compute_marginals(quant.distribution, res.cell_space, dims=1, normalize_interior=True)
    assert set(m1.keys()) == {(0,), (1,)}
    assert m1[(0,)].shape == (20,)
    assert m1[(1,)].shape == (24,)
    assert np.isclose(m1[(0,)].sum(), 1.0, atol=1e-12)
    assert np.isclose(m1[(1,)].sum(), 1.0, atol=1e-12)

    m2 = compute_marginals(quant.distribution, res.cell_space, dims=2, normalize_interior=True)
    assert m2[(0, 1)].shape == (20, 24)
    np.testing.assert_allclose(m2[(0, 1)].sum(axis=1), m1[(0,)], atol=1e-12)
    np.testing.assert_allclose(m2[(0, 1)].sum(axis=0), m1[(1,)], atol=1e-12)

    pdf0 = marginal_pdf(m1[(0,)], res.cell_space, (0,))
    assert np.isclose(np.sum(pdf0 * res.cell_space.cell_widths[0]), 1.0, atol=1e-12)


def test_absorption_probabilities_match_basins() -> None:
    cfg = GCMConfig(
        large_cell_size=(41,),
        small_cell_size=(4,),
        state_space=[(-2.0, 2.0)],
        mode="ode",
        step_size=0.02,
        mapping_time=0.4,
    )
    res = build_gcm(cfg, bistable_1d())
    qual = analyze_qualitative(res.adjacency_matrix, sink_cell=res.sink_cell)
    probs = absorption_probabilities(res.transition_matrix, qual)

    assert probs.shape == (42, qual.num_attractors + 1)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)

    # Exclusive basin cells of attractor k must have absorption probability 1 into attractor k
    for k, exc in enumerate(qual.exclusive_domains):
        np.testing.assert_allclose(probs[exc, k], 1.0, atol=1e-7)
    # Center cell (origin) splits ~50/50 between the two symmetric attractors
    assert abs(probs[20, 0] - 0.5) < 0.05
    assert abs(probs[20, 1] - 0.5) < 0.05
