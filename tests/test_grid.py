"""Unit tests for CellGrid discretization, scalar broadcasting, and SoA coordinate mapping."""

import numpy as np
import pytest

from gcm.grid import CellGrid


@pytest.mark.parametrize(
    "grid_shape,subdivisions,bounds",
    [
        ((10,), (3,), [(-2.0, 2.0)]),
        ((4, 5), (2, 3), [(-1.0, 1.0), (0.0, 5.0)]),
        ((3, 4, 5), (2, 2, 2), [(-1.0, 2.0), (0.0, 4.0), (-3.0, 3.0)]),
        ((2, 3, 2, 2), (2, 1, 2, 1), [(-1, 1), (-2, 2), (0, 1), (0, 2)]),
    ],
)
def test_index_roundtrip_and_centers(grid_shape, subdivisions, bounds) -> None:
    cell_grid = CellGrid(bounds=bounds, grid_shape=grid_shape, subdivisions=subdivisions)
    all_cells = np.arange(cell_grid.num_cells)

    multi = cell_grid.cell_to_multi_index(all_cells)
    assert multi.shape == (cell_grid.num_cells, cell_grid.dimension)
    recovered = cell_grid.multi_index_to_cell(multi)
    np.testing.assert_array_equal(recovered, all_cells)

    centers = cell_grid.cell_centers(all_cells)
    mapped_back = cell_grid.points_to_cells(centers)
    np.testing.assert_array_equal(mapped_back, all_cells)


def test_scalar_broadcasting_and_flat_bounds() -> None:
    cell_grid = CellGrid(bounds=[-1.0, 1.0, -2.0, 2.0], grid_shape=12, subdivisions=3)
    assert cell_grid.dimension == 2
    assert cell_grid.grid_shape == (12, 12)
    assert cell_grid.subdivisions == (3, 3)
    assert cell_grid.num_cells == 144
    assert cell_grid.subcells_per_cell == 9


def test_sample_points_soa_matches_parent_cells_and_centers() -> None:
    cell_grid = CellGrid(bounds=[(-2.0, 3.0), (1.0, 5.0)], grid_shape=(5, 4), subdivisions=(3, 2))
    cell_ids = np.array([0, 7, 19])
    points_soa = cell_grid.sample_points_soa(cell_ids, repeat_count=2)
    assert points_soa.shape == (2, 3 * 6 * 2)

    mapped = cell_grid.map_points_soa_to_cells(points_soa)
    expected = np.repeat(cell_ids, cell_grid.subcells_per_cell * 2)
    np.testing.assert_array_equal(mapped, expected)

    # Mean of sub-cell sample points equals exact parent cell center
    points = cell_grid.sample_points(cell_ids)
    centers = cell_grid.cell_centers(cell_ids)
    mean_points = points.reshape(3, cell_grid.subcells_per_cell, 2).mean(axis=1)
    np.testing.assert_allclose(mean_points, centers, atol=1e-12)


def test_points_to_cells_boundaries_and_nan_policy() -> None:
    cell_grid = CellGrid(bounds=[(0.0, 4.0), (0.0, 4.0)], grid_shape=4, subdivisions=2)
    points = np.array(
        [
            [0.0, 0.0],
            [3.9999999, 3.9999999],
            [4.0, 2.0],
            [-0.1, 1.0],
            [np.nan, 1.0],
            [np.inf, 1.0],
        ]
    )
    cells = cell_grid.points_to_cells(points, nan_policy="sink")
    np.testing.assert_array_equal(cells, [0, 15, 16, 16, 16, 16])

    with pytest.raises(FloatingPointError):
        cell_grid.points_to_cells(points, nan_policy="raise")
