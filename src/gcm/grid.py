"""State-space discretization and vectorized cell coordinate transformations.

Replaces MATLAB's ``Z_K.m``, ``K_Z.m``, ``G.m``, ``smG.m``, and ``F.m`` with
fully vectorized NumPy operations and precomputed sub-cell offsets.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .config import GCMConfig, NanPolicyType


class CellSpace:
    """Discretized N-dimensional state space for Generalized Cell Mapping.

    Cells are indexed ``0 .. num_cells - 1`` in C-order (row-major).
    Index ``sink_cell == num_cells`` represents the exterior sink/trap cell.
    """

    def __init__(
        self,
        large_cell_size: Sequence[int],
        small_cell_size: Sequence[int],
        state_space: Sequence[tuple[float, float]] | Sequence[float] | np.ndarray,
    ) -> None:
        self.large_cell_size: tuple[int, ...] = tuple(int(x) for x in large_cell_size)
        self.small_cell_size: tuple[int, ...] = tuple(int(x) for x in small_cell_size)
        self.dimension: int = len(self.large_cell_size)

        if self.dimension == 0 or len(self.small_cell_size) != self.dimension:
            raise ValueError("large_cell_size and small_cell_size must have matching non-zero length.")

        bounds = np.asarray(state_space, dtype=np.float64)
        if bounds.ndim == 1:
            if bounds.size != 2 * self.dimension:
                raise ValueError("Flat state_space length must equal 2 * dimension.")
            bounds = bounds.reshape(self.dimension, 2)
        if bounds.shape != (self.dimension, 2):
            raise ValueError(f"Expected state_space shape ({self.dimension}, 2), got {bounds.shape}.")

        self.low: np.ndarray = bounds[:, 0].copy()
        self.high: np.ndarray = bounds[:, 1].copy()
        if np.any(self.low >= self.high):
            raise ValueError("Each lower bound must be strictly less than its upper bound.")

        self.num_cells: int = math.prod(self.large_cell_size)
        self.sink_cell: int = self.num_cells
        self.num_states: int = self.num_cells + 1
        self.num_subcells: int = math.prod(self.small_cell_size)

        self._large_arr: np.ndarray = np.array(self.large_cell_size, dtype=np.int64)
        self._small_arr: np.ndarray = np.array(self.small_cell_size, dtype=np.int64)

        self.cell_widths: np.ndarray = (self.high - self.low) / self._large_arr
        self.subcell_widths: np.ndarray = self.cell_widths / self._small_arr

        # Precompute relative sub-cell center offsets inside any large cell (shape: (num_subcells, d))
        axes_offsets = [
            (np.arange(s, dtype=np.float64) + 0.5) * w
            for s, w in zip(self.small_cell_size, self.subcell_widths)
        ]
        grids = np.meshgrid(*axes_offsets, indexing="ij")
        self.subcell_offsets: np.ndarray = np.stack([g.ravel() for g in grids], axis=-1)

        # Precompute C-order strides for fast linear <-> multi-index conversion
        strides = np.ones(self.dimension, dtype=np.int64)
        for i in range(self.dimension - 2, -1, -1):
            strides[i] = strides[i + 1] * self.large_cell_size[i + 1]
        self._strides: np.ndarray = strides

    @classmethod
    def from_config(cls, config: GCMConfig) -> CellSpace:
        return cls(
            large_cell_size=config.large_cell_tuple,
            small_cell_size=config.small_cell_tuple,
            state_space=config.bounds,
        )

    def cell_to_multi_index(self, cell_ids: np.ndarray | Sequence[int]) -> np.ndarray:
        """Convert 0-based cell IDs to multi-indices of shape ``(N, d)``. (Replaces ``Z_K.m``)"""
        ids = np.asarray(cell_ids, dtype=np.int64)
        if ids.size == 0:
            return np.empty((0, self.dimension), dtype=np.int64)
        if np.any((ids < 0) | (ids >= self.num_cells)):
            raise ValueError(f"cell_ids must be in [0, {self.num_cells - 1}].")
        coords = np.unravel_index(ids, self.large_cell_size, order="C")
        return np.stack(coords, axis=-1).astype(np.int64, copy=False)

    def multi_index_to_cell(self, multi_indices: np.ndarray) -> np.ndarray:
        """Convert multi-indices of shape ``(N, d)`` to 0-based cell IDs. (Replaces ``K_Z.m``)"""
        idx = np.asarray(multi_indices, dtype=np.int64)
        if idx.size == 0:
            return np.empty((0,), dtype=np.int64)
        if idx.ndim != 2 or idx.shape[1] != self.dimension:
            raise ValueError(f"Expected multi_indices shape (N, {self.dimension}), got {idx.shape}.")
        return idx @ self._strides

    def cell_centers(self, cell_ids: np.ndarray | Sequence[int]) -> np.ndarray:
        """Return physical center coordinates of shape ``(N, d)`` for given cell IDs. (Replaces ``G.m``)"""
        multi = self.cell_to_multi_index(cell_ids)
        if multi.shape[0] == 0:
            return np.empty((0, self.dimension), dtype=np.float64)
        return self.low + (multi + 0.5) * self.cell_widths

    def cell_bounds(self, cell_ids: np.ndarray | Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` vertex arrays of shape ``(N, d)`` for given cell IDs."""
        multi = self.cell_to_multi_index(cell_ids)
        if multi.shape[0] == 0:
            empty = np.empty((0, self.dimension), dtype=np.float64)
            return empty, empty.copy()
        lower = self.low + multi * self.cell_widths
        upper = lower + self.cell_widths
        return lower, upper

    def sample_points(self, cell_ids: np.ndarray | Sequence[int]) -> np.ndarray:
        """Return sub-cell center coordinates for a batch of cells. (Replaces ``smG.m``)

        Output shape is ``(len(cell_ids) * num_subcells, dimension)``, grouped contiguously
        by input cell order.
        """
        multi = self.cell_to_multi_index(cell_ids)
        n_batch = multi.shape[0]
        if n_batch == 0:
            return np.empty((0, self.dimension), dtype=np.float64)
        lower = self.low + multi * self.cell_widths  # (B, d)
        pts = lower[:, None, :] + self.subcell_offsets[None, :, :]  # (B, S, d)
        return pts.reshape(n_batch * self.num_subcells, self.dimension)

    def points_to_cells(
        self,
        points: np.ndarray,
        nan_policy: NanPolicyType = "sink",
    ) -> np.ndarray:
        """Map continuous state points of shape ``(M, d)`` to cell IDs. (Replaces ``F.m``)

        Points outside ``[low, high)`` in any dimension are mapped to ``sink_cell``.
        Non-finite points (NaN / Inf) are mapped to ``sink_cell`` if ``nan_policy == 'sink'``,
        or raise a ``FloatingPointError`` if ``nan_policy == 'raise'``.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        if pts.shape[1] != self.dimension:
            raise ValueError(f"Expected points shape (M, {self.dimension}), got {pts.shape}.")

        n_pts = pts.shape[0]
        if n_pts == 0:
            return np.empty((0,), dtype=np.int64)

        finite_mask = np.all(np.isfinite(pts), axis=1)
        if not np.all(finite_mask) and nan_policy == "raise":
            n_bad = int(np.sum(~finite_mask))
            raise FloatingPointError(
                f"{n_bad} trajectory points became NaN or Inf during integration. "
                "Reduce step_size, inspect the dynamical equation, or set nan_policy='sink'."
            )

        in_bounds = finite_mask & np.all((pts >= self.low) & (pts < self.high), axis=1)
        cell_ids = np.full(n_pts, self.sink_cell, dtype=np.int64)

        if np.any(in_bounds):
            valid_pts = pts[in_bounds]
            multi = np.floor((valid_pts - self.low) / self.cell_widths).astype(np.int64)
            # Guard against floating-point edge where (high - eps - low) / width rounds to N_k
            np.clip(multi, 0, self._large_arr - 1, out=multi)
            cell_ids[in_bounds] = multi @ self._strides

        return cell_ids

    def axis_centers(self, axis: int) -> np.ndarray:
        """Return 1D array of cell center coordinates along a single dimension."""
        if not (0 <= axis < self.dimension):
            raise IndexError(f"axis {axis} out of range for dimension {self.dimension}.")
        return self.low[axis] + (np.arange(self.large_cell_size[axis], dtype=np.float64) + 0.5) * self.cell_widths[axis]

    def reshape_grid(self, values: np.ndarray) -> np.ndarray:
        """Reshape a 1D vector of length ``num_cells`` or ``num_states`` into ``large_cell_size``."""
        arr = np.asarray(values)
        if arr.shape == (self.num_states,):
            arr = arr[:-1]
        elif arr.shape != (self.num_cells,):
            raise ValueError(
                f"Expected vector of length {self.num_cells} or {self.num_states}, got {arr.shape}."
            )
        return arr.reshape(self.large_cell_size, order="C")
