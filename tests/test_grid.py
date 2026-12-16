"""Unit tests for CellSpace discretization and coordinate conversions."""

import numpy as np
import pytest

from gcm.grid import CellSpace


@pytest.mark.parametrize(
    "large,small,bounds",
    [
        ((10,), (3,), [(-2.0, 2.0)]),
        ((4, 5), (2, 3), [(-1.0, 1.0), (0.0, 5.0)]),
        ((3, 4, 5), (2, 2, 2), [(-1.0, 2.0), (0.0, 4.0), (-3.0, 3.0)]),
        ((2, 3, 2, 2), (2, 1, 2, 1), [(-1, 1), (-2, 2), (0, 1), (0, 2)]),
    ],
)
def test_index_roundtrip_and_centers(large, small, bounds) -> None:
    cs = CellSpace(large, small, bounds)
    all_ids = np.arange(cs.num_cells)

    multi = cs.cell_to_multi_index(all_ids)
    assert multi.shape == (cs.num_cells, cs.dimension)
    recovered = cs.multi_index_to_cell(multi)
    np.testing.assert_array_equal(recovered, all_ids)

    centers = cs.cell_centers(all_ids)
    mapped_back = cs.points_to_cells(centers)
    np.testing.assert_array_equal(mapped_back, all_ids)


def test_sample_points_stay_inside_parent_cells() -> None:
    cs = CellSpace((5, 4), (3, 2), [(-2.0, 3.0), (1.0, 5.0)])
    cell_ids = np.array([0, 7, 19])
    pts = cs.sample_points(cell_ids)
    assert pts.shape == (3 * 6, 2)

    mapped = cs.points_to_cells(pts)
    expected = np.repeat(cell_ids, cs.num_subcells)
    np.testing.assert_array_equal(mapped, expected)

    # Check mean of subcell centers equals cell center
    centers = cs.cell_centers(cell_ids)
    mean_pts = pts.reshape(3, cs.num_subcells, 2).mean(axis=1)
    np.testing.assert_allclose(mean_pts, centers, atol=1e-12)


def test_points_to_cells_boundaries_and_nan_policy() -> None:
    cs = CellSpace((4, 4), (2, 2), [(0.0, 4.0), (0.0, 4.0)])
    pts = np.array(
        [
            [0.0, 0.0],          # exact lower bound -> cell 0
            [3.9999999, 3.9999999],  # near upper bound -> cell 15
            [4.0, 2.0],          # exact upper bound -> sink
            [-0.1, 1.0],         # below lower bound -> sink
            [np.nan, 1.0],       # NaN -> sink
            [np.inf, 1.0],       # Inf -> sink
        ]
    )
    cells = cs.points_to_cells(pts, nan_policy="sink")
    np.testing.assert_array_equal(cells, [0, 15, 16, 16, 16, 16])

    with pytest.raises(FloatingPointError):
        cs.points_to_cells(pts, nan_policy="raise")
