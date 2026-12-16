"""Qualitative global topological analysis for Generalized Cell Mapping.

Replaces MATLAB's ``Integrating.m``, ``Gabow.m``, ``Gabowwolf.m``, ``CMP.m``,
``FCMP.m``, ``GSLY.m``, and ``matly.m`` with Cython-accelerated iterative Tarjan
SCC decomposition and O(V + E) condensed-DAG BFS reachability.

Fixes two major bugs in the original MATLAB codebase:
1. Recursion-limit stack overflow in recursive ``Gabowwolf.m`` on large grids.
2. Un-expanded condensed indices when plotting per-attractor basins ``D`` in ``NEWplot.m``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph


@dataclass
class QualitativeResult:
    """Global dynamical structures extracted from the GCM directed graph."""

    num_cells: int
    sink_cell: int
    num_sccs: int
    scc_labels: np.ndarray              # Shape (num_cells + 1,), SCC id of every cell
    condensed_graph: sp.csr_matrix      # Strict DAG of shape (num_sccs, num_sccs)
    cell_group: np.ndarray              # >0 attractors & sink, <0 saddles, 0 transient
    attractors: list[np.ndarray]        # Per-attractor sorted cell ID arrays (excludes sink)
    saddles: list[np.ndarray]           # Per-saddle sorted cell ID arrays
    attractor_cells: np.ndarray         # FIR: union of all real attractor cells
    saddle_cells: np.ndarray            # SEC: union of all saddle cells
    domains: list[np.ndarray]           # D: per-attractor basin cells (original cell IDs!)
    exclusive_domains: list[np.ndarray] # Per-attractor interior basin cells (excluding boundaries)
    trap_domain: np.ndarray             # trapD: cells that can reach the sink/trap cell
    boundary_cells: np.ndarray          # Cells reaching >= 2 persistent groups (attractors + sink)
    domain_union: np.ndarray            # D1: cells reaching >= 1 real attractor (incl. boundaries)
    domain_interior: np.ndarray         # D2: cells reaching exclusively 1 real attractor (excl. boundaries)
    stable_manifolds: list[np.ndarray]  # Per-saddle backward reachable cells
    unstable_manifolds: list[np.ndarray]# Per-saddle forward reachable non-persistent cells
    stable_manifold: np.ndarray         # SM: union of all saddle stable manifolds
    unstable_manifold: np.ndarray       # UM: union of all saddle unstable manifolds
    analysis_time_seconds: float

    @property
    def num_attractors(self) -> int:
        return len(self.attractors)

    @property
    def num_saddles(self) -> int:
        return len(self.saddles)

    def summary(self) -> str:
        """Human-readable summary of discovered global dynamical structures."""
        lines = [
            f"Qualitative GCM Analysis ({self.analysis_time_seconds:.4f}s)",
            f"  Total regular cells : {self.num_cells} (+ 1 sink cell)",
            f"  SCC count           : {self.num_sccs}",
            f"  Attractors (FIR)    : {self.num_attractors} groups ({self.attractor_cells.size} cells)",
        ]
        for idx, (att, dom, exc) in enumerate(
            zip(self.attractors, self.domains, self.exclusive_domains), start=1
        ):
            lines.append(
                f"    - Attractor {idx}: {att.size} cells | basin={dom.size} (exclusive={exc.size})"
            )
        lines.extend(
            [
                f"  Saddles (SEC)       : {self.num_saddles} groups ({self.saddle_cells.size} cells)",
                f"  Domain union (D1)   : {self.domain_union.size} cells",
                f"  Domain interior (D2): {self.domain_interior.size} cells",
                f"  Boundary cells      : {self.boundary_cells.size} cells",
                f"  Trap domain (trapD) : {self.trap_domain.size} cells",
                f"  Stable manifold (SM): {self.stable_manifold.size} cells",
                f"  Unstable manifold   : {self.unstable_manifold.size} cells",
            ]
        )
        return "\n".join(lines)


def _expand_sccs(
    scc_ids: np.ndarray,
    scc_labels: np.ndarray,
    num_sccs: int,
) -> np.ndarray:
    """Expand an array of SCC IDs into sorted original cell IDs in O(N)."""
    if scc_ids.size == 0:
        return np.empty((0,), dtype=np.int64)
    mask = np.zeros(num_sccs, dtype=bool)
    mask[scc_ids] = True
    return np.flatnonzero(mask[scc_labels]).astype(np.int64, copy=False)


def analyze_qualitative(
    adjacency_matrix: sp.spmatrix,
    sink_cell: int | None = None,
) -> QualitativeResult:
    """Perform full global topological analysis on a GCM directed graph.

    Steps:
    1. Iterative Tarjan SCC decomposition via ``scipy.sparse.csgraph.connected_components``.
    2. O(E) graph condensation into a strict DAG over SCCs.
    3. Classification into Persistent Groups (attractors + sink), Unstable Invariant
       Sets (saddles), and Transient Cells.
    4. Cython-accelerated BFS on the condensed DAG and its transpose to compute
       per-attractor domains of attraction, basin boundaries, trap domain, and
       stable/unstable manifolds of saddles.
    """
    t_start = time.perf_counter()

    adj = adjacency_matrix.tocsr()
    n_states = adj.shape[0]
    if adj.shape != (n_states, n_states):
        raise ValueError("adjacency_matrix must be square.")
    if n_states < 2:
        raise ValueError("adjacency_matrix must have at least 2 states (1 cell + 1 sink).")

    if sink_cell is None:
        sink_cell = n_states - 1
    if not (0 <= sink_cell < n_states):
        raise ValueError(f"sink_cell {sink_cell} out of range [0, {n_states - 1}].")
    num_cells = n_states - 1

    # 1. Strongly Connected Components (iterative Tarjan in compiled Cython)
    num_sccs, scc_labels = csgraph.connected_components(
        adj, directed=True, connection="strong", return_labels=True
    )
    scc_labels = scc_labels.astype(np.int64, copy=False)
    scc_sizes = np.bincount(scc_labels, minlength=num_sccs)

    # Pre-group cells by SCC ID for O(|SCC|) single-component extraction
    sort_order = np.argsort(scc_labels, kind="mergesort")
    scc_offsets = np.zeros(num_sccs + 1, dtype=np.int64)
    np.cumsum(scc_sizes, out=scc_offsets[1:])

    # 2. Build strict condensed DAG in O(E)
    coo = adj.tocoo()
    cu = scc_labels[coo.row]
    cv = scc_labels[coo.col]
    cross = cu != cv
    if np.any(cross):
        condensed = sp.csr_matrix(
            (np.ones(int(np.sum(cross)), dtype=np.int8), (cu[cross], cv[cross])),
            shape=(num_sccs, num_sccs),
        )
        condensed.sum_duplicates()
        condensed.data[:] = 1
    else:
        condensed = sp.csr_matrix((num_sccs, num_sccs), dtype=np.int8)

    out_degree = np.diff(condensed.indptr)
    has_self_loop = adj.diagonal() != 0

    # 3. Identify recurrent SCCs: size > 1 OR singleton with self-loop
    is_recurrent = scc_sizes > 1
    singleton_self_loop_cells = np.flatnonzero(has_self_loop & (scc_sizes[scc_labels] == 1))
    is_recurrent[scc_labels[singleton_self_loop_cells]] = True

    sink_scc = int(scc_labels[sink_cell])

    # Classify recurrent SCCs into real attractors (out_deg == 0) and saddles (out_deg > 0)
    # Sort deterministically by smallest member cell index
    def _first_cell(scc_id: int) -> int:
        return int(sort_order[scc_offsets[scc_id]])

    attractor_sccs: list[int] = []
    saddle_sccs: list[int] = []
    for c in range(num_sccs):
        if c == sink_scc or not is_recurrent[c]:
            continue
        if out_degree[c] == 0:
            attractor_sccs.append(c)
        else:
            saddle_sccs.append(c)

    attractor_sccs.sort(key=_first_cell)
    saddle_sccs.sort(key=_first_cell)

    # Populate cell_group (matches CMP.m sign convention)
    cell_group = np.zeros(n_states, dtype=np.int64)
    attractors: list[np.ndarray] = []
    for idx, c in enumerate(attractor_sccs, start=1):
        members = sort_order[scc_offsets[c] : scc_offsets[c + 1]].astype(np.int64, copy=True)
        attractors.append(members)
        cell_group[members] = idx
    cell_group[sink_cell] = len(attractor_sccs) + 1

    saddles: list[np.ndarray] = []
    for idx, c in enumerate(saddle_sccs, start=1):
        members = sort_order[scc_offsets[c] : scc_offsets[c + 1]].astype(np.int64, copy=True)
        saddles.append(members)
        cell_group[members] = -idx

    attractor_cells = (
        np.sort(np.concatenate(attractors)) if attractors else np.empty((0,), dtype=np.int64)
    )
    saddle_cells = (
        np.sort(np.concatenate(saddles)) if saddles else np.empty((0,), dtype=np.int64)
    )

    # Persistent SCC mask (attractors + sink)
    persistent_scc_mask = np.zeros(num_sccs, dtype=bool)
    if attractor_sccs:
        persistent_scc_mask[attractor_sccs] = True
    persistent_scc_mask[sink_scc] = True

    # 4. Reachability via Cython BFS on condensed DAG and reversed condensed DAG
    condensed_rev = condensed.T.tocsr()

    persistent_reach_count = np.zeros(num_sccs, dtype=np.int32)
    domain_scc_lists: list[np.ndarray] = []

    for att_scc in attractor_sccs:
        reached = csgraph.breadth_first_order(
            condensed_rev, i_start=att_scc, directed=True, return_predecessors=False
        )
        # Exclude the attractor SCC itself (and any other persistent SCCs, though out_deg==0 prevents them)
        reached = reached[~persistent_scc_mask[reached]]
        domain_scc_lists.append(reached)
        persistent_reach_count[reached] += 1

    # Sink / trap cell backward reachability
    trap_reached = csgraph.breadth_first_order(
        condensed_rev, i_start=sink_scc, directed=True, return_predecessors=False
    )
    trap_reached = trap_reached[~persistent_scc_mask[trap_reached]]
    persistent_reach_count[trap_reached] += 1

    # Expand per-attractor domains, exclusive domains, boundaries, trap domain
    domains = [_expand_sccs(sccs, scc_labels, num_sccs) for sccs in domain_scc_lists]
    exclusive_domains = [
        _expand_sccs(sccs[persistent_reach_count[sccs] == 1], scc_labels, num_sccs)
        for sccs in domain_scc_lists
    ]
    trap_domain = _expand_sccs(trap_reached, scc_labels, num_sccs)

    boundary_sccs = np.flatnonzero((persistent_reach_count > 1) & (~persistent_scc_mask))
    boundary_cells = _expand_sccs(boundary_sccs, scc_labels, num_sccs)

    # D1: union of all real attractor domains; D2: D1 minus boundaries
    reaches_any_attractor = np.zeros(num_sccs, dtype=bool)
    for sccs in domain_scc_lists:
        reaches_any_attractor[sccs] = True

    domain_union_sccs = np.flatnonzero(reaches_any_attractor)
    domain_interior_sccs = np.flatnonzero(reaches_any_attractor & (persistent_reach_count == 1))
    domain_union = _expand_sccs(domain_union_sccs, scc_labels, num_sccs)
    domain_interior = _expand_sccs(domain_interior_sccs, scc_labels, num_sccs)

    # Stable manifolds (backward BFS from each saddle) & Unstable manifolds (forward BFS from each saddle)
    stable_manifolds: list[np.ndarray] = []
    unstable_manifolds: list[np.ndarray] = []
    sm_mask = np.zeros(num_sccs, dtype=bool)
    um_mask = np.zeros(num_sccs, dtype=bool)

    for sad_scc in saddle_sccs:
        # Backward reachability to saddle (excluding the saddle itself & persistent SCCs)
        sm_reached = csgraph.breadth_first_order(
            condensed_rev, i_start=sad_scc, directed=True, return_predecessors=False
        )
        sm_reached = sm_reached[(sm_reached != sad_scc) & (~persistent_scc_mask[sm_reached])]
        sm_mask[sm_reached] = True
        stable_manifolds.append(_expand_sccs(sm_reached, scc_labels, num_sccs))

        # Forward reachability from saddle (excluding the saddle itself & persistent SCCs)
        um_reached = csgraph.breadth_first_order(
            condensed, i_start=sad_scc, directed=True, return_predecessors=False
        )
        um_reached = um_reached[(um_reached != sad_scc) & (~persistent_scc_mask[um_reached])]
        um_mask[um_reached] = True
        unstable_manifolds.append(_expand_sccs(um_reached, scc_labels, num_sccs))

    stable_manifold = _expand_sccs(np.flatnonzero(sm_mask), scc_labels, num_sccs)
    unstable_manifold = _expand_sccs(np.flatnonzero(um_mask), scc_labels, num_sccs)

    elapsed = time.perf_counter() - t_start
    return QualitativeResult(
        num_cells=num_cells,
        sink_cell=sink_cell,
        num_sccs=num_sccs,
        scc_labels=scc_labels,
        condensed_graph=condensed,
        cell_group=cell_group,
        attractors=attractors,
        saddles=saddles,
        attractor_cells=attractor_cells,
        saddle_cells=saddle_cells,
        domains=domains,
        exclusive_domains=exclusive_domains,
        trap_domain=trap_domain,
        boundary_cells=boundary_cells,
        domain_union=domain_union,
        domain_interior=domain_interior,
        stable_manifolds=stable_manifolds,
        unstable_manifolds=unstable_manifolds,
        stable_manifold=stable_manifold,
        unstable_manifold=unstable_manifold,
        analysis_time_seconds=elapsed,
    )
