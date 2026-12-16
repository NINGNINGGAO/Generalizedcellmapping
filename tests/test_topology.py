"""Unit tests for topological SCC, basin, boundary, and O(V+E) manifold extraction."""

import numpy as np
import scipy.sparse as sp

from gcm import CellMapping, analyze_topology, bistable_1d, double_well_duffing, henon_map


def test_synthetic_digraph_exact_structures_and_chained_saddles() -> None:
    """Verify exact basins, boundaries, and manifolds including saddle-to-saddle connections.

    Nodes (0..11 regular, 12 sink):
      0 <-> 1  : 2-cycle attractor A1
      2 -> 2   : fixed-point attractor A2
      3 <-> 4  : 2-cycle saddle S1, exits: 3->0 and 4->11
      11 -> 2  : transient on UM(S1), exclusive basin of A2
      5 -> 3   : transient on SM(S1), reaches A1 & A2 => boundary
      6 -> 0   : exclusive basin of A1
      7 -> 2   : exclusive basin of A2
      8 -> 12  : exclusive escape basin
      9 -> 9, 9 -> 3 : saddle S2 that feeds into saddle S1! (so S2 in SM(S1) and S1 in UM(S2))
      10 -> 9  : transient on SM(S2) & SM(S1)
      12 -> 12 : sink cell
    """
    edges = [
        (0, 1), (1, 0),
        (2, 2),
        (3, 4), (4, 3), (3, 0), (4, 11),
        (11, 2),
        (5, 3),
        (6, 0),
        (7, 2),
        (8, 12),
        (9, 9), (9, 3),
        (10, 9),
        (12, 12),
    ]
    rows, cols = zip(*edges)
    adj = sp.csr_matrix((np.ones(len(edges), dtype=np.int8), (rows, cols)), shape=(13, 13))

    topology = analyze_topology(adj, sink_index=12)

    assert topology.num_attractors == 2
    np.testing.assert_array_equal(topology.attractors[0], [0, 1])
    np.testing.assert_array_equal(topology.attractors[1], [2])

    assert topology.num_saddles == 2
    np.testing.assert_array_equal(topology.saddles[0], [3, 4])
    np.testing.assert_array_equal(topology.saddles[1], [9])

    np.testing.assert_array_equal(topology.exclusive_basins[0], [6])
    np.testing.assert_array_equal(topology.exclusive_basins[1], [7, 11])
    np.testing.assert_array_equal(topology.escape_basin, [8])
    np.testing.assert_array_equal(topology.exclusive_escape_basin, [8])
    np.testing.assert_array_equal(topology.boundary_cells, [3, 4, 5, 9, 10])

    # Exact O(V+E) multi-source union must equal union of per-saddle manifolds!
    expected_sm = np.union1d(
        topology.saddle_stable_manifold(0), topology.saddle_stable_manifold(1)
    )
    expected_um = np.union1d(
        topology.saddle_unstable_manifold(0), topology.saddle_unstable_manifold(1)
    )
    np.testing.assert_array_equal(topology.stable_manifold_cells, expected_sm)
    np.testing.assert_array_equal(topology.unstable_manifold_cells, expected_um)
    np.testing.assert_array_equal(topology.stable_manifold_cells, [5, 9, 10])
    np.testing.assert_array_equal(topology.unstable_manifold_cells, [3, 4, 11])


def test_bistable_1d_attractors_and_origin_saddle() -> None:
    model = CellMapping.from_ode(bistable_1d(), grid_shape=81, subdivisions=4, mapping_time=0.4)
    topology = model.analyze_topology()

    assert topology.num_attractors == 2
    att_centers = sorted(
        float(model.cell_grid.cell_centers(att).mean()) for att in topology.attractors
    )
    assert abs(att_centers[0] - (-1.0)) < 0.1
    assert abs(att_centers[1] - 1.0) < 0.1
    assert topology.num_saddles >= 1
    assert abs(float(model.cell_grid.cell_centers(topology.saddle_cells).mean())) < 0.1


def test_double_well_2d_topology() -> None:
    model = CellMapping.from_ode(
        double_well_duffing(damping=0.35), grid_shape=41, subdivisions=3, mapping_time=1.0
    )
    topology = model.analyze_topology()
    assert topology.num_attractors == 2
    centers = sorted(
        model.cell_grid.cell_centers(att).mean(axis=0).tolist() for att in topology.attractors
    )
    assert abs(centers[0][0] - (-1.0)) < 0.15
    assert abs(centers[1][0] - 1.0) < 0.15
    assert topology.num_saddles >= 1
    assert topology.boundary_cells.size > 0
    assert topology.stable_manifold_cells.size > 0
    assert topology.unstable_manifold_cells.size > 0


def test_henon_map_closed_attractor_and_escape_basin() -> None:
    model = CellMapping.from_map(henon_map(a=1.2, b=0.3), grid_shape=60, subdivisions=3)
    topology = model.analyze_topology()
    assert topology.num_attractors >= 1
    assert topology.num_saddles >= 1
    assert topology.escape_basin.size > 0


def test_deep_chain_no_recursion_limit() -> None:
    length = 25_000
    rows = np.append(np.arange(length, dtype=np.int64), length)
    cols = np.append(np.minimum(np.arange(length, dtype=np.int64) + 1, length), length)
    adj = sp.csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(length + 1, length + 1))

    topology = analyze_topology(adj, sink_index=length)
    assert topology.num_attractors == 0
    assert topology.escape_basin.size == length
