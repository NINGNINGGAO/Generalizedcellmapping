"""Global topological analysis of Generalized Cell Mapping digraphs.

Uses compiled Cython iterative Tarjan SCC decomposition, O(E) DAG condensation,
and O(V + E) multi-source BFS + SpMV manifold extraction (scaling linearly even
when thousands of saddles exist).

Correspondence with classical GCM terminology:
- ``attractors`` / ``attractor_cells``: Persistent groups (FIR)
- ``saddles`` / ``saddle_cells``: Unstable invariant sets / periodic saddles (SEC)
- ``basins``: Per-attractor domains of attraction (D)
- ``exclusive_basins``: Per-attractor interior basins excluding boundaries
- ``escape_basin``: Domain of attraction of the exterior sink/trap cell (trapD)
- ``bounded_domain``: Union of all attractor basins including boundaries (D1)
- ``interior_domain``: Union of exclusive attractor basins excluding boundaries (D2)
- ``boundary_cells``: Multi-domicile cells reaching >= 2 persistent groups
- ``stable_manifold_cells`` / ``unstable_manifold_cells``: Saddle manifolds (SM / UM)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph


def _expand_components_to_cells(
    component_ids: np.ndarray,
    component_labels: np.ndarray,
    num_components: int,
) -> np.ndarray:
    """Expand an array of SCC component IDs to sorted original cell indices in O(N)."""
    if component_ids.size == 0:
        return np.empty((0,), dtype=np.int64)
    mask = np.zeros(num_components, dtype=bool)
    mask[component_ids] = True
    return np.flatnonzero(mask[component_labels]).astype(np.int64, copy=False)


def _multi_source_reachable_mask(
    graph: sp.csr_matrix,
    source_nodes: list[int],
) -> np.ndarray:
    """Return a boolean mask of all vertices reachable from any vertex in ``source_nodes`` in O(V+E).

    Appends a single virtual super-source vertex connected to ``source_nodes`` and
    runs one compiled Cython BFS.
    """
    num_nodes = graph.shape[0]
    reachable = np.zeros(num_nodes, dtype=bool)
    if not source_nodes:
        return reachable

    sources = np.asarray(source_nodes, dtype=graph.indices.dtype)
    # Build (num_nodes + 1) x (num_nodes + 1) CSR by appending one super-source row
    aug_indptr = np.empty(num_nodes + 2, dtype=graph.indptr.dtype)
    aug_indptr[:-1] = graph.indptr
    aug_indptr[-1] = graph.indptr[-1] + sources.size
    aug_indices = np.concatenate([graph.indices, sources])
    aug_data = np.ones(aug_indices.size, dtype=np.int8)
    augmented = sp.csr_matrix(
        (aug_data, aug_indices, aug_indptr),
        shape=(num_nodes + 1, num_nodes + 1),
        copy=False,
    )

    visited = csgraph.breadth_first_order(
        augmented, i_start=num_nodes, directed=True, return_predecessors=False
    )
    visited = visited[visited < num_nodes]
    reachable[visited] = True
    return reachable


@dataclass
class TopologyAnalysis:
    """Global dynamical structures extracted from a GCM directed transition graph."""

    num_cells: int
    sink_index: int
    num_components: int
    component_labels: np.ndarray
    condensed_dag: sp.csr_matrix
    cell_classification: np.ndarray
    attractor_components: tuple[int, ...]
    saddle_components: tuple[int, ...]
    sink_component: int
    attractors: tuple[np.ndarray, ...]
    saddles: tuple[np.ndarray, ...]
    attractor_cells: np.ndarray
    saddle_cells: np.ndarray
    basins: tuple[np.ndarray, ...]
    exclusive_basins: tuple[np.ndarray, ...]
    escape_basin: np.ndarray
    exclusive_escape_basin: np.ndarray
    boundary_cells: np.ndarray
    bounded_domain: np.ndarray
    interior_domain: np.ndarray
    stable_manifold_cells: np.ndarray
    unstable_manifold_cells: np.ndarray
    elapsed_seconds: float

    @property
    def num_attractors(self) -> int:
        return len(self.attractors)

    @property
    def num_saddles(self) -> int:
        return len(self.saddles)

    def _persistent_component_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_components, dtype=bool)
        if self.attractor_components:
            mask[list(self.attractor_components)] = True
        mask[self.sink_component] = True
        return mask

    def saddle_stable_manifold(self, saddle_index: int) -> np.ndarray:
        """Compute original cell indices on the stable manifold of one specific saddle."""
        if not (0 <= saddle_index < self.num_saddles):
            raise IndexError(f"saddle_index {saddle_index} out of range [0, {self.num_saddles - 1}].")
        saddle_comp = self.saddle_components[saddle_index]
        persistent_mask = self._persistent_component_mask()
        reversed_dag = self.condensed_dag.T.tocsr()
        reached = csgraph.breadth_first_order(
            reversed_dag, i_start=saddle_comp, directed=True, return_predecessors=False
        )
        reached = reached[(reached != saddle_comp) & (~persistent_mask[reached])]
        return _expand_components_to_cells(reached, self.component_labels, self.num_components)

    def saddle_unstable_manifold(self, saddle_index: int) -> np.ndarray:
        """Compute original cell indices on the unstable manifold of one specific saddle."""
        if not (0 <= saddle_index < self.num_saddles):
            raise IndexError(f"saddle_index {saddle_index} out of range [0, {self.num_saddles - 1}].")
        saddle_comp = self.saddle_components[saddle_index]
        persistent_mask = self._persistent_component_mask()
        reached = csgraph.breadth_first_order(
            self.condensed_dag, i_start=saddle_comp, directed=True, return_predecessors=False
        )
        reached = reached[(reached != saddle_comp) & (~persistent_mask[reached])]
        return _expand_components_to_cells(reached, self.component_labels, self.num_components)

    def summary(self) -> str:
        """Return a formatted report of discovered global dynamical structures."""
        lines = [
            f"GCM Topological Analysis ({self.elapsed_seconds:.4f}s)",
            f"  Regular cells       : {self.num_cells:,} (+ 1 sink cell)",
            f"  SCC components      : {self.num_components:,}",
            f"  Attractors          : {self.num_attractors} ({self.attractor_cells.size:,} cells)",
        ]
        for idx, (att, basin, exclusive) in enumerate(
            zip(self.attractors, self.basins, self.exclusive_basins), start=1
        ):
            lines.append(
                f"    - Attractor {idx:<2d}    : {att.size:,} cells | "
                f"basin={basin.size:,} (exclusive={exclusive.size:,})"
            )
        lines.extend(
            [
                f"  Saddles             : {self.num_saddles} ({self.saddle_cells.size:,} cells)",
                f"  Bounded domain      : {self.bounded_domain.size:,} cells",
                f"  Interior domain     : {self.interior_domain.size:,} cells",
                f"  Boundary cells      : {self.boundary_cells.size:,} cells",
                f"  Escape basin        : {self.escape_basin.size:,} cells "
                f"(exclusive={self.exclusive_escape_basin.size:,})",
                f"  Stable manifold     : {self.stable_manifold_cells.size:,} cells",
                f"  Unstable manifold   : {self.unstable_manifold_cells.size:,} cells",
            ]
        )
        return "\n".join(lines)


def analyze_topology(
    adjacency_matrix: sp.spmatrix,
    sink_index: int | None = None,
) -> TopologyAnalysis:
    """Extract attractors, saddles, basins, boundaries, and invariant manifolds from a GCM graph."""
    start_time = time.perf_counter()

    adjacency = adjacency_matrix.tocsr()
    num_states = adjacency.shape[0]
    if adjacency.shape != (num_states, num_states):
        raise ValueError("adjacency_matrix must be square.")
    if num_states < 2:
        raise ValueError("adjacency_matrix must have at least 2 states (1 cell + 1 sink).")

    if sink_index is None:
        sink_index = num_states - 1
    if not (0 <= sink_index < num_states):
        raise ValueError(f"sink_index {sink_index} out of range [0, {num_states - 1}].")
    num_cells = num_states - 1

    # 1. Iterative Tarjan SCC decomposition in compiled Cython: O(V + E)
    num_components, component_labels = csgraph.connected_components(
        adjacency, directed=True, connection="strong", return_labels=True
    )
    component_labels = component_labels.astype(np.int64, copy=False)
    component_sizes = np.bincount(component_labels, minlength=num_components)

    # Pre-group cells by SCC ID for O(|SCC|) member lookup
    sorted_cells = np.argsort(component_labels, kind="mergesort")
    component_offsets = np.zeros(num_components + 1, dtype=np.int64)
    np.cumsum(component_sizes, out=component_offsets[1:])

    # 2. Build strict condensed DAG (no self-loops) in O(E)
    coo = adjacency.tocoo()
    source_comp = component_labels[coo.row]
    target_comp = component_labels[coo.col]
    cross_edges = source_comp != target_comp
    if np.any(cross_edges):
        condensed_dag = sp.csr_matrix(
            (
                np.ones(int(np.sum(cross_edges)), dtype=np.int8),
                (source_comp[cross_edges], target_comp[cross_edges]),
            ),
            shape=(num_components, num_components),
        )
        condensed_dag.sum_duplicates()
        condensed_dag.data[:] = 1
    else:
        condensed_dag = sp.csr_matrix((num_components, num_components), dtype=np.int8)

    out_degrees = np.diff(condensed_dag.indptr)
    has_self_loop = adjacency.diagonal() != 0

    # 3. Classify recurrent components (SCC size > 1 or singleton with self-loop)
    is_recurrent = component_sizes > 1
    singleton_self_loops = np.flatnonzero(has_self_loop & (component_sizes[component_labels] == 1))
    is_recurrent[component_labels[singleton_self_loops]] = True

    sink_component = int(component_labels[sink_index])

    def first_member_cell(comp_id: int) -> int:
        return int(sorted_cells[component_offsets[comp_id]])

    attractor_comp_list: list[int] = []
    saddle_comp_list: list[int] = []
    for comp_id in range(num_components):
        if comp_id == sink_component or not is_recurrent[comp_id]:
            continue
        if out_degrees[comp_id] == 0:
            attractor_comp_list.append(comp_id)
        else:
            saddle_comp_list.append(comp_id)

    attractor_comp_list.sort(key=first_member_cell)
    saddle_comp_list.sort(key=first_member_cell)

    cell_classification = np.zeros(num_states, dtype=np.int64)
    attractors_list: list[np.ndarray] = []
    for label_id, comp_id in enumerate(attractor_comp_list, start=1):
        members = sorted_cells[component_offsets[comp_id] : component_offsets[comp_id + 1]].astype(
            np.int64, copy=True
        )
        attractors_list.append(members)
        cell_classification[members] = label_id
    cell_classification[sink_index] = len(attractor_comp_list) + 1

    saddles_list: list[np.ndarray] = []
    for label_id, comp_id in enumerate(saddle_comp_list, start=1):
        members = sorted_cells[component_offsets[comp_id] : component_offsets[comp_id + 1]].astype(
            np.int64, copy=True
        )
        saddles_list.append(members)
        cell_classification[members] = -label_id

    attractor_cells = (
        np.sort(np.concatenate(attractors_list))
        if attractors_list
        else np.empty((0,), dtype=np.int64)
    )
    saddle_cells = (
        np.sort(np.concatenate(saddles_list))
        if saddles_list
        else np.empty((0,), dtype=np.int64)
    )

    persistent_mask = np.zeros(num_components, dtype=bool)
    if attractor_comp_list:
        persistent_mask[attractor_comp_list] = True
    persistent_mask[sink_component] = True

    # 4. Basin of attraction & boundary reachability via Cython BFS on reversed DAG
    reversed_dag = condensed_dag.T.tocsr()
    persistent_reach_count = np.zeros(num_components, dtype=np.int32)
    basin_comp_lists: list[np.ndarray] = []

    for att_comp in attractor_comp_list:
        reached = csgraph.breadth_first_order(
            reversed_dag, i_start=att_comp, directed=True, return_predecessors=False
        )
        reached = reached[~persistent_mask[reached]]
        basin_comp_lists.append(reached)
        persistent_reach_count[reached] += 1

    escape_reached = csgraph.breadth_first_order(
        reversed_dag, i_start=sink_component, directed=True, return_predecessors=False
    )
    escape_reached = escape_reached[~persistent_mask[escape_reached]]
    persistent_reach_count[escape_reached] += 1

    basins = tuple(
        _expand_components_to_cells(comps, component_labels, num_components)
        for comps in basin_comp_lists
    )
    exclusive_basins = tuple(
        _expand_components_to_cells(
            comps[persistent_reach_count[comps] == 1], component_labels, num_components
        )
        for comps in basin_comp_lists
    )
    escape_basin = _expand_components_to_cells(escape_reached, component_labels, num_components)
    exclusive_escape_basin = _expand_components_to_cells(
        escape_reached[persistent_reach_count[escape_reached] == 1],
        component_labels,
        num_components,
    )

    boundary_components = np.flatnonzero((persistent_reach_count > 1) & (~persistent_mask))
    boundary_cells = _expand_components_to_cells(
        boundary_components, component_labels, num_components
    )

    reaches_any_attractor = np.zeros(num_components, dtype=bool)
    for comps in basin_comp_lists:
        reaches_any_attractor[comps] = True

    bounded_domain = _expand_components_to_cells(
        np.flatnonzero(reaches_any_attractor), component_labels, num_components
    )
    interior_domain = _expand_components_to_cells(
        np.flatnonzero(reaches_any_attractor & (persistent_reach_count == 1)),
        component_labels,
        num_components,
    )

    # 5. O(V + E) exact stable & unstable manifold unions via single multi-source BFS + SpMV
    if saddle_comp_list:
        reach_to_saddles = _multi_source_reachable_mask(reversed_dag, saddle_comp_list)
        stable_comp_mask = ((condensed_dag @ reach_to_saddles.astype(np.int8)) > 0) & (~persistent_mask)
        stable_manifold_cells = _expand_components_to_cells(
            np.flatnonzero(stable_comp_mask), component_labels, num_components
        )

        reach_from_saddles = _multi_source_reachable_mask(condensed_dag, saddle_comp_list)
        unstable_comp_mask = ((reversed_dag @ reach_from_saddles.astype(np.int8)) > 0) & (~persistent_mask)
        unstable_manifold_cells = _expand_components_to_cells(
            np.flatnonzero(unstable_comp_mask), component_labels, num_components
        )
    else:
        stable_manifold_cells = np.empty((0,), dtype=np.int64)
        unstable_manifold_cells = np.empty((0,), dtype=np.int64)

    elapsed = time.perf_counter() - start_time
    return TopologyAnalysis(
        num_cells=num_cells,
        sink_index=sink_index,
        num_components=num_components,
        component_labels=component_labels,
        condensed_dag=condensed_dag,
        cell_classification=cell_classification,
        attractor_components=tuple(attractor_comp_list),
        saddle_components=tuple(saddle_comp_list),
        sink_component=sink_component,
        attractors=tuple(attractors_list),
        saddles=tuple(saddles_list),
        attractor_cells=attractor_cells,
        saddle_cells=saddle_cells,
        basins=basins,
        exclusive_basins=exclusive_basins,
        escape_basin=escape_basin,
        exclusive_escape_basin=exclusive_escape_basin,
        boundary_cells=boundary_cells,
        bounded_domain=bounded_domain,
        interior_domain=interior_domain,
        stable_manifold_cells=stable_manifold_cells,
        unstable_manifold_cells=unstable_manifold_cells,
        elapsed_seconds=elapsed,
    )
