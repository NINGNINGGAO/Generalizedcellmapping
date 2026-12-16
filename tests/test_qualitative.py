"""Unit tests for qualitative SCC, basin, boundary, and manifold analysis."""

import numpy as np
import scipy.sparse as sp

from gcm.config import GCMConfig
from gcm.mapping import build_gcm
from gcm.qualitative import analyze_qualitative
from gcm.systems import bistable_1d, double_well_duffing, henon_map


def test_synthetic_digraph_exact_structures() -> None:
    """Hand-crafted directed graph verifying every qualitative output exactly.

    Nodes:
      0 <-> 1 : 2-cycle attractor A1
      2 -> 2  : fixed-point attractor A2
      3 <-> 4 : 2-cycle saddle S1, with outgoing edges 3->0 (to A1) and 4->2 (to A2)
      5 -> 3  : transient on stable manifold of S1 (can reach A1 & A2 => boundary!)
      6 -> 0  : transient exclusively in basin of A1
      7 -> 2  : transient exclusively in basin of A2
      8 -> 9  : transient reaching sink cell 9 (trap domain)
      4 -> 10 -> 2 : node 10 is on unstable manifold of S1 AND exclusively in basin of A2
      9 -> 9  : sink / trap cell (last index = 11? let's put sink at index 10!)
    """
    # Let's use 11 nodes (0..9 regular, 10 sink):
    # Attractor A1: {0, 1} (0<->1)
    # Attractor A2: {2} (2->2)
    # Saddle S1: {3, 4} (3<->4), exits: 3->0 and 4->9
    # Node 9: 9->2 (on UM of S1, exclusive basin of A2)
    # Node 5: 5->3 (on SM of S1, reaches A1 and A2 => boundary!)
    # Node 6: 6->0 (exclusive basin of A1)
    # Node 7: 7->2 (exclusive basin of A2)
    # Node 8: 8->10 (exclusive trap domain)
    # Sink cell 10: 10->10
    edges = [
        (0, 1), (1, 0),
        (2, 2),
        (3, 4), (4, 3), (3, 0), (4, 9),
        (9, 2),
        (5, 3),
        (6, 0),
        (7, 2),
        (8, 10),
        (10, 10),
    ]
    rows, cols = zip(*edges)
    adj = sp.csr_matrix((np.ones(len(edges), dtype=np.int8), (rows, cols)), shape=(11, 11))

    qual = analyze_qualitative(adj, sink_cell=10)

    assert qual.num_attractors == 2
    np.testing.assert_array_equal(qual.attractors[0], [0, 1])
    np.testing.assert_array_equal(qual.attractors[1], [2])
    np.testing.assert_array_equal(qual.attractor_cells, [0, 1, 2])

    assert qual.num_saddles == 1
    np.testing.assert_array_equal(qual.saddles[0], [3, 4])
    np.testing.assert_array_equal(qual.saddle_cells, [3, 4])

    # Domain of A1: {3, 4, 5, 6}; exclusive domain of A1: {6}
    np.testing.assert_array_equal(qual.domains[0], [3, 4, 5, 6])
    np.testing.assert_array_equal(qual.exclusive_domains[0], [6])

    # Domain of A2: {3, 4, 5, 7, 9}; exclusive domain of A2: {7, 9}
    np.testing.assert_array_equal(qual.domains[1], [3, 4, 5, 7, 9])
    np.testing.assert_array_equal(qual.exclusive_domains[1], [7, 9])

    # Boundary cells (reach both A1 and A2): {3, 4, 5}
    np.testing.assert_array_equal(qual.boundary_cells, [3, 4, 5])
    np.testing.assert_array_equal(qual.domain_union, [3, 4, 5, 6, 7, 9])
    np.testing.assert_array_equal(qual.domain_interior, [6, 7, 9])

    # Trap domain: {8}
    np.testing.assert_array_equal(qual.trap_domain, [8])

    # Stable manifold of S1: {5}; Unstable manifold of S1: {9}
    np.testing.assert_array_equal(qual.stable_manifold, [5])
    np.testing.assert_array_equal(qual.unstable_manifold, [9])


def test_bistable_1d_finds_two_attractors_and_saddle_at_origin() -> None:
    cfg = GCMConfig(
        large_cell_size=(81,),  # odd number => center cell 40 brackets x=0!
        small_cell_size=(4,),
        state_space=[(-2.0, 2.0)],
        mode="ode",
        step_size=0.02,
        mapping_time=0.4,
    )
    res = build_gcm(cfg, bistable_1d())
    qual = analyze_qualitative(res.adjacency_matrix, sink_cell=res.sink_cell)

    assert qual.num_attractors == 2
    att_centers = sorted(float(res.cell_space.cell_centers(a).mean()) for a in qual.attractors)
    assert abs(att_centers[0] - (-1.0)) < 0.1
    assert abs(att_centers[1] - 1.0) < 0.1

    # Origin cell 40 has points flowing both left & right, and stays near 0 => saddle or boundary
    assert qual.num_saddles >= 1
    sad_center = float(res.cell_space.cell_centers(qual.saddle_cells).mean())
    assert abs(sad_center) < 0.1


def test_double_well_2d_attractors_and_basins() -> None:
    cfg = GCMConfig(
        large_cell_size=(41, 41),
        small_cell_size=(3, 3),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="ode",
        step_size=0.05,
        mapping_time=1.0,
    )
    res = build_gcm(cfg, double_well_duffing(damping=0.35))
    qual = analyze_qualitative(res.adjacency_matrix, sink_cell=res.sink_cell)

    assert qual.num_attractors == 2
    centers = sorted(res.cell_space.cell_centers(a).mean(axis=0).tolist() for a in qual.attractors)
    assert abs(centers[0][0] - (-1.0)) < 0.15
    assert abs(centers[1][0] - 1.0) < 0.15
    assert qual.num_saddles >= 1
    assert qual.boundary_cells.size > 0
    assert qual.stable_manifold.size > 0
    assert qual.unstable_manifold.size > 0


def test_henon_map_finds_strange_attractor_and_escape_domain() -> None:
    cfg = GCMConfig(
        large_cell_size=(60, 60),
        small_cell_size=(3, 3),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="map",
        map_steps=1,
    )
    res = build_gcm(cfg, henon_map(a=1.2, b=0.3))
    qual = analyze_qualitative(res.adjacency_matrix, sink_cell=res.sink_cell)
    assert qual.num_attractors >= 1
    assert qual.num_saddles >= 1
    assert qual.trap_domain.size > 0


def test_deep_chain_does_not_hit_recursion_limit() -> None:
    """MATLAB recursive Gabowwolf crashed around depth 1000; Python iterative Tarjan handles 20,000+."""
    n = 20_000
    rows = np.arange(n, dtype=np.int64)
    cols = np.minimum(rows + 1, n)
    # Add self-loop at sink cell n
    rows = np.append(rows, n)
    cols = np.append(cols, n)
    adj = sp.csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n + 1, n + 1))

    qual = analyze_qualitative(adj, sink_cell=n)
    assert qual.num_attractors == 0
    assert qual.trap_domain.size == n
