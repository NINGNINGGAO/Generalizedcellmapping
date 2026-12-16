"""Unit tests for Markov distribution evolution, marginals, and boundary-restricted absorption."""

import numpy as np

from gcm import CellMapping, bistable_1d, double_well_duffing, marginal_density


def test_stationary_distribution_and_localized_evolution() -> None:
    model = CellMapping.from_ode(bistable_1d(), grid_shape=40, subdivisions=3, mapping_time=0.4)
    stationary = model.stationary_distribution(max_steps=200, tol=1e-10)

    assert stationary.converged
    assert np.isclose(np.sum(stationary.probabilities), 1.0, atol=1e-12)
    assert stationary.interior_probability > 0.99
    assert stationary.escape_probability < 0.01

    right_evolution = model.evolve(steps=100, initial_cells=np.arange(25, 38))
    x_centers = model.cell_grid.axis_centers(0)
    mean_x = float(
        np.sum(right_evolution.interior_probabilities * x_centers)
        / right_evolution.interior_probability
    )
    assert abs(mean_x - 1.0) < 0.1


def test_marginals_1d_and_2d_and_density_normalization() -> None:
    model = CellMapping.from_ode(
        double_well_duffing(), grid_shape=(20, 24), subdivisions=2, mapping_time=0.5
    )
    evolution = model.evolve(steps=30)

    m1 = model.marginals(evolution, dims=1, normalize_interior=True)
    assert set(m1.keys()) == {(0,), (1,)}
    assert m1[(0,)].shape == (20,)
    assert m1[(1,)].shape == (24,)
    assert np.isclose(m1[(0,)].sum(), 1.0, atol=1e-12)
    assert np.isclose(m1[(1,)].sum(), 1.0, atol=1e-12)

    m2 = model.marginals(evolution, dims=2, normalize_interior=True)
    assert m2[(0, 1)].shape == (20, 24)
    np.testing.assert_allclose(m2[(0, 1)].sum(axis=1), m1[(0,)], atol=1e-12)
    np.testing.assert_allclose(m2[(0, 1)].sum(axis=0), m1[(1,)], atol=1e-12)

    pdf0 = marginal_density(m1[(0,)], model.cell_grid, (0,))
    assert np.isclose(np.sum(pdf0 * model.cell_grid.cell_widths[0]), 1.0, atol=1e-12)


def test_boundary_restricted_absorption_probabilities_are_exact() -> None:
    model = CellMapping.from_ode(bistable_1d(), grid_shape=41, subdivisions=4, mapping_time=0.4)
    topology = model.analyze_topology()
    absorption = model.absorption_probabilities(topology)

    assert absorption.shape == (42, topology.num_attractors + 1)
    np.testing.assert_allclose(absorption.sum(axis=1), 1.0, atol=1e-9)

    # Verify Bellman fixed-point identity P @ B == B everywhere!
    residual = np.max(np.abs(model.transition_matrix @ absorption - absorption))
    assert residual < 1e-10

    # Exclusive basin cells must absorb with probability 1
    for idx, exclusive in enumerate(topology.exclusive_basins):
        np.testing.assert_allclose(absorption[exclusive, idx], 1.0, atol=1e-9)

    # Origin cell (index 20) splits symmetrically ~50/50
    assert abs(absorption[20, 0] - 0.5) < 0.05
    assert abs(absorption[20, 1] - 0.5) < 0.05
