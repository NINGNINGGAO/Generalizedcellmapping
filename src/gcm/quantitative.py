"""Quantitative Markov-chain analysis for Generalized Cell Mapping.

Replaces MATLAB's ``MATANA.m`` and the marginal computation in ``GRA.m`` (fixing
the multi-dimensional summation bug), and adds stationary-distribution convergence
checks and exact absorption probability analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .grid import CellSpace
from .qualitative import QualitativeResult


@dataclass
class QuantitativeResult:
    """Result of Markov probability distribution evolution."""

    distribution: np.ndarray  # Length num_states (index -1 is sink cell)
    steps_executed: int
    converged: bool
    l1_diff: float

    @property
    def sink_probability(self) -> float:
        return float(self.distribution[-1])

    @property
    def interior_probability(self) -> float:
        return float(np.sum(self.distribution[:-1]))

    @property
    def interior_distribution(self) -> np.ndarray:
        return self.distribution[:-1]


def evolve_distribution(
    transition_matrix: sp.spmatrix,
    steps: int = 100,
    initial_cells: Sequence[int] | np.ndarray | None = None,
    initial_distribution: np.ndarray | None = None,
    tol: float | None = None,
    include_sink_in_uniform: bool = False,
) -> QuantitativeResult:
    """Evolve a probability distribution under the GCM Markov chain ``p^{k+1} = P^T p^k``.

    Parameters
    ----------
    transition_matrix:
        Row-stochastic sparse matrix ``P`` of shape ``(N + 1, N + 1)`` where
        ``P[i, j]`` is the probability of transitioning from cell ``i`` to cell ``j``.
    steps:
        Maximum number of Markov iterations (``>= 0``).
    initial_cells:
        Optional 0-based cell indices to initialize with uniform probability mass.
    initial_distribution:
        Optional explicit initial probability vector of length ``N + 1`` (or ``N``,
        in which case sink probability is initialized to 0). Normalized automatically.
    tol:
        Optional L1 convergence tolerance ``||p^{k+1} - p^k||_1 < tol`` for early
        stopping (useful for computing stationary / invariant distributions).
    include_sink_in_uniform:
        If ``True`` and neither ``initial_cells`` nor ``initial_distribution`` is
        given, initializes uniformly over all ``N + 1`` states (matching MATLAB
        ``MATANA.m``). Default ``False`` puts uniform mass on interior cells ``0..N-1``.
    """
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}.")
    if tol is not None and tol < 0:
        raise ValueError(f"tol must be >= 0, got {tol}.")

    n_states = transition_matrix.shape[0]
    if transition_matrix.shape != (n_states, n_states):
        raise ValueError("transition_matrix must be square.")

    if initial_distribution is not None and initial_cells is not None:
        raise ValueError("Specify at most one of initial_cells or initial_distribution.")

    if initial_distribution is not None:
        arr = np.asarray(initial_distribution, dtype=np.float64)
        if arr.shape == (n_states - 1,):
            p = np.zeros(n_states, dtype=np.float64)
            p[:-1] = arr
        elif arr.shape == (n_states,):
            p = arr.copy()
        else:
            raise ValueError(
                f"initial_distribution must have shape ({n_states},) or ({n_states - 1},), "
                f"got {arr.shape}."
            )
        if np.any(p < 0) or not np.all(np.isfinite(p)):
            raise ValueError("initial_distribution must contain finite non-negative values.")
        total = float(np.sum(p))
        if total <= 0.0:
            raise ValueError("initial_distribution must have positive sum.")
        p /= total
    elif initial_cells is not None:
        cells = np.asarray(initial_cells, dtype=np.int64).ravel()
        if cells.size == 0:
            raise ValueError("initial_cells cannot be empty.")
        if np.any((cells < 0) | (cells >= n_states)):
            raise ValueError(f"initial_cells must be in [0, {n_states - 1}].")
        unique_cells = np.unique(cells)
        p = np.zeros(n_states, dtype=np.float64)
        p[unique_cells] = 1.0 / unique_cells.size
    else:
        p = np.zeros(n_states, dtype=np.float64)
        if include_sink_in_uniform or n_states == 1:
            p[:] = 1.0 / n_states
        else:
            p[:-1] = 1.0 / (n_states - 1)

    # Pre-transpose once to CSR so each SpMV is cache-friendly
    pt = transition_matrix.T.tocsr()

    l1_diff = 0.0
    converged = steps == 0
    executed = 0

    for step in range(1, steps + 1):
        p_next = pt @ p
        l1_diff = float(np.sum(np.abs(p_next - p)))
        p = p_next
        executed = step
        if tol is not None and l1_diff < tol:
            converged = True
            break

    # Guard against tiny numerical drift while preserving non-negativity
    np.maximum(p, 0.0, out=p)
    total = float(np.sum(p))
    if total > 0.0:
        p /= total

    return QuantitativeResult(
        distribution=p,
        steps_executed=executed,
        converged=converged,
        l1_diff=l1_diff,
    )


def compute_marginals(
    distribution: np.ndarray,
    cell_space: CellSpace,
    dims: int | Iterable[tuple[int, ...]] = 1,
    normalize_interior: bool = False,
) -> dict[tuple[int, ...], np.ndarray]:
    """Compute marginal probability distributions over 1D, 2D, or arbitrary axis subsets.

    Parameters
    ----------
    distribution:
        1D array of length ``num_states`` (sink cell is excluded) or ``num_cells``.
    cell_space:
        Discretized state space defining grid shape.
    dims:
        Either an integer ``k`` (computes all ``C(d, k)`` k-dimensional marginals) or
        an explicit iterable of axis tuples, e.g. ``[(0,), (1,), (0, 1)]``.
    normalize_interior:
        If ``True``, renormalizes interior grid probabilities to sum to 1 before
        marginalizing (conditioning on trajectories remaining inside the state space).
    """
    grid = cell_space.reshape_grid(distribution).astype(np.float64, copy=True)
    if normalize_interior:
        mass = float(np.sum(grid))
        if mass > 0.0:
            grid /= mass

    d = cell_space.dimension
    if isinstance(dims, int):
        if dims < 1 or dims > d:
            raise ValueError(f"dims must be in [1, {d}], got {dims}.")
        axis_groups: list[tuple[int, ...]] = list(combinations(range(d), dims))
    else:
        axis_groups = [tuple(int(ax) for ax in grp) for grp in dims]
        for grp in axis_groups:
            if len(grp) == 0 or len(set(grp)) != len(grp):
                raise ValueError(f"Invalid axis tuple: {grp}.")
            if any(ax < 0 or ax >= d for ax in grp):
                raise ValueError(f"Axis out of range for dimension {d}: {grp}.")

    all_axes = set(range(d))
    marginals: dict[tuple[int, ...], np.ndarray] = {}
    for grp in axis_groups:
        sum_axes = tuple(sorted(all_axes - set(grp)))
        marg = grid.sum(axis=sum_axes) if sum_axes else grid.copy()
        # Ensure output axes match the requested order in `grp`
        sorted_grp = tuple(sorted(grp))
        if sorted_grp != grp:
            perm = [sorted_grp.index(ax) for ax in grp]
            marg = np.transpose(marg, axes=perm)
        marginals[grp] = marg

    return marginals


def marginal_pdf(
    marginal_probs: np.ndarray,
    cell_space: CellSpace,
    axes: tuple[int, ...],
) -> np.ndarray:
    """Convert discrete marginal cell probabilities into probability density values."""
    volume = float(np.prod([cell_space.cell_widths[ax] for ax in axes]))
    return np.asarray(marginal_probs, dtype=np.float64) / volume


def absorption_probabilities(
    transition_matrix: sp.spmatrix,
    qualitative: QualitativeResult,
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> np.ndarray:
    """Compute exact absorption probability of every cell into each persistent group.

    Returns an array ``B`` of shape ``(num_states, num_attractors + 1)``, where:
    - Column ``k`` (``0 <= k < num_attractors``) is the probability that a trajectory
      starting in cell ``i`` is eventually absorbed into attractor ``k``.
    - Last column (index ``-1``) is the probability of eventually escaping to the sink cell.

    Solves ``(I - Q) B_T = R`` on the transient/saddle states using sparse linear
    algebra (with automatic fallback to power iteration if needed).
    """
    p_csr = transition_matrix.tocsr()
    n_states = p_csr.shape[0]
    n_attractors = len(qualitative.attractors)
    n_groups = n_attractors + 1  # attractors + sink cell

    probs = np.zeros((n_states, n_groups), dtype=np.float64)
    persistent_mask = np.zeros(n_states, dtype=bool)

    for idx, att_cells in enumerate(qualitative.attractors):
        probs[att_cells, idx] = 1.0
        persistent_mask[att_cells] = True

    probs[qualitative.sink_cell, -1] = 1.0
    persistent_mask[qualitative.sink_cell] = True

    transient_idx = np.flatnonzero(~persistent_mask)
    if transient_idx.size == 0:
        return probs

    # Partition P on transient rows into Q (transient -> transient) and R (transient -> persistent)
    p_trans = p_csr[transient_idx, :]
    q_mat = p_trans[:, transient_idx]
    rhs = p_trans @ probs  # (n_trans, n_groups), since probs is 0 on transient rows

    n_trans = transient_idx.size
    a_mat = sp.eye(n_trans, format="csc", dtype=np.float64) - q_mat.tocsc()

    solved = False
    if n_trans <= 50_000:
        try:
            lu = spla.splu(a_mat)
            sol = np.column_stack([lu.solve(rhs[:, k]) for k in range(n_groups)])
            if np.all(np.isfinite(sol)):
                probs[transient_idx, :] = np.clip(sol, 0.0, 1.0)
                solved = True
        except RuntimeError:
            solved = False

    if not solved:
        # Iterative relaxation: B^{k+1} = Q B^k + R
        b_cur = np.zeros((n_trans, n_groups), dtype=np.float64)
        for _ in range(max_iter):
            b_next = q_mat @ b_cur + rhs
            diff = float(np.max(np.abs(b_next - b_cur)))
            b_cur = b_next
            if diff < tol:
                break
        probs[transient_idx, :] = np.clip(b_cur, 0.0, 1.0)

    # Normalize each row to sum to 1 (handles minor floating-point round-off)
    row_sums = probs.sum(axis=1, keepdims=True)
    nonzero = row_sums[:, 0] > 0
    probs[nonzero] /= row_sums[nonzero]
    return probs
