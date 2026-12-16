"""State-space grid discretization and vectorized coordinate-index conversions.

Provides :class:`CellGrid`, supporting both standard row-major ``(N, d)`` arrays
and cache-friendly Structure-of-Arrays (SoA) ``(d, N)`` layouts used internally
by the numerical integrators.
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

NanPolicy = Literal["sink", "raise"]


def normalize_bounds(
    bounds: Sequence[tuple[float, float]] | Sequence[float] | np.ndarray,
    dimension: int | None = None,
) -> tuple[tuple[float, float], ...]:
    """Normalize state-space bounds from ``[(lo, hi), ...]`` or flat ``[lo0, hi0, ...]``."""
    array = np.asarray(bounds, dtype=np.float64)
    if array.ndim == 1:
        if array.size == 0 or array.size % 2 != 0:
            raise ValueError(
                f"Flat bounds must have a positive even length, got {array.size}."
            )
        array = array.reshape(-1, 2)
    elif array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"bounds must have shape (dimension, 2), got {array.shape}.")

    inferred_dim = int(array.shape[0])
    if dimension is not None and inferred_dim != dimension:
        raise ValueError(
            f"bounds dimension ({inferred_dim}) does not match expected dimension ({dimension})."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("All bounds values must be finite numbers.")

    result: list[tuple[float, float]] = []
    for axis in range(inferred_dim):
        lower, upper = float(array[axis, 0]), float(array[axis, 1])
        if lower >= upper:
            raise ValueError(
                f"Axis {axis}: lower bound ({lower}) must be strictly less than upper bound ({upper})."
            )
        result.append((lower, upper))
    return tuple(result)


def normalize_shape(
    shape: int | Sequence[int],
    dimension: int,
    name: str,
) -> tuple[int, ...]:
    """Normalize a per-axis integer shape, broadcasting a single scalar across all axes."""
    if isinstance(shape, (int, np.integer)):
        values = (int(shape),) * dimension
    else:
        values = tuple(int(value) for value in shape)
        if len(values) == 1 and dimension > 1:
            values = values * dimension

    if len(values) != dimension:
        raise ValueError(
            f"{name} length ({len(values)}) must match state-space dimension ({dimension})."
        )
    if any(value <= 0 for value in values):
        raise ValueError(f"All entries in {name} must be positive integers, got {values}.")
    return values


class CellGrid:
    """Discretized N-dimensional state space for Generalized Cell Mapping.

    Regular cells are indexed ``0 .. num_cells - 1`` in C-order (row-major).
    Index ``sink_index == num_cells`` represents the exterior absorbing sink/trap cell.
    """

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]] | Sequence[float] | np.ndarray,
        grid_shape: int | Sequence[int],
        subdivisions: int | Sequence[int] = 2,
    ) -> None:
        self.bounds: tuple[tuple[float, float], ...] = normalize_bounds(bounds)
        self.dimension: int = len(self.bounds)
        self.grid_shape: tuple[int, ...] = normalize_shape(grid_shape, self.dimension, "grid_shape")
        self.subdivisions: tuple[int, ...] = normalize_shape(
            subdivisions, self.dimension, "subdivisions"
        )

        self.lower_bounds: np.ndarray = np.array([b[0] for b in self.bounds], dtype=np.float64)
        self.upper_bounds: np.ndarray = np.array([b[1] for b in self.bounds], dtype=np.float64)

        self.num_cells: int = math.prod(self.grid_shape)
        self.sink_index: int = self.num_cells
        self.num_states: int = self.num_cells + 1
        self.subcells_per_cell: int = math.prod(self.subdivisions)

        self._grid_shape_array: np.ndarray = np.array(self.grid_shape, dtype=np.int64)
        self._subdivisions_array: np.ndarray = np.array(self.subdivisions, dtype=np.int64)

        self.cell_widths: np.ndarray = (self.upper_bounds - self.lower_bounds) / self._grid_shape_array
        self.inv_cell_widths: np.ndarray = 1.0 / self.cell_widths
        self.subcell_widths: np.ndarray = self.cell_widths / self._subdivisions_array

        # Precompute relative sub-cell center offsets inside any cell in both (S, d) and SoA (d, S)
        axis_offsets = [
            (np.arange(count, dtype=np.float64) + 0.5) * width
            for count, width in zip(self.subdivisions, self.subcell_widths)
        ]
        mesh = np.meshgrid(*axis_offsets, indexing="ij")
        self.subcell_offsets_soa: np.ndarray = np.ascontiguousarray(
            np.stack([coord.ravel() for coord in mesh], axis=0), dtype=np.float64
        )  # shape: (dimension, subcells_per_cell)
        self.subcell_offsets: np.ndarray = np.ascontiguousarray(self.subcell_offsets_soa.T)

        # Precompute C-order linear strides
        strides = np.ones(self.dimension, dtype=np.int64)
        for axis in range(self.dimension - 2, -1, -1):
            strides[axis] = strides[axis + 1] * self.grid_shape[axis + 1]
        self.strides: np.ndarray = strides

    def cell_to_multi_index(self, cell_indices: np.ndarray | Sequence[int]) -> np.ndarray:
        """Convert 0-based cell indices to multi-indices of shape ``(N, dimension)``."""
        indices = np.asarray(cell_indices, dtype=np.int64)
        if indices.size == 0:
            return np.empty((0, self.dimension), dtype=np.int64)
        if np.any((indices < 0) | (indices >= self.num_cells)):
            raise ValueError(f"cell_indices must lie in [0, {self.num_cells - 1}].")
        unraveled = np.unravel_index(indices, self.grid_shape, order="C")
        return np.stack(unraveled, axis=-1).astype(np.int64, copy=False)

    def multi_index_to_cell(self, multi_indices: np.ndarray) -> np.ndarray:
        """Convert multi-indices of shape ``(N, dimension)`` to 0-based linear cell indices."""
        indices = np.asarray(multi_indices, dtype=np.int64)
        if indices.size == 0:
            return np.empty((0,), dtype=np.int64)
        if indices.ndim != 2 or indices.shape[1] != self.dimension:
            raise ValueError(
                f"Expected multi_indices shape (N, {self.dimension}), got {indices.shape}."
            )
        return indices @ self.strides

    def cell_centers(self, cell_indices: np.ndarray | Sequence[int]) -> np.ndarray:
        """Return physical center coordinates of shape ``(N, dimension)`` for given cells."""
        multi = self.cell_to_multi_index(cell_indices)
        if multi.shape[0] == 0:
            return np.empty((0, self.dimension), dtype=np.float64)
        return self.lower_bounds + (multi + 0.5) * self.cell_widths

    def cell_bounds(self, cell_indices: np.ndarray | Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower_corners, upper_corners)`` of shape ``(N, dimension)``."""
        multi = self.cell_to_multi_index(cell_indices)
        if multi.shape[0] == 0:
            empty = np.empty((0, self.dimension), dtype=np.float64)
            return empty, empty.copy()
        lower_corners = self.lower_bounds + multi * self.cell_widths
        return lower_corners, lower_corners + self.cell_widths

    def sample_points_soa(
        self,
        cell_indices: np.ndarray | Sequence[int],
        repeat_count: int = 1,
    ) -> np.ndarray:
        """Generate sub-cell center sample points in contiguous SoA layout ``(dimension, M)``.

        Points are ordered contiguously by cell (and by Monte Carlo repetition when
        ``repeat_count > 1``), so cell ``i`` occupies slice
        ``[i * subcells_per_cell * repeat_count : (i + 1) * subcells_per_cell * repeat_count]``.
        """
        indices = np.asarray(cell_indices, dtype=np.int64)
        batch_size = indices.size
        samples_per_cell = self.subcells_per_cell * repeat_count
        total_points = batch_size * samples_per_cell
        if total_points == 0:
            return np.empty((self.dimension, 0), dtype=np.float64)

        coords_soa = np.empty((self.dimension, total_points), dtype=np.float64)
        unraveled = np.unravel_index(indices, self.grid_shape, order="C")

        for axis in range(self.dimension):
            cell_starts = self.lower_bounds[axis] + unraveled[axis] * self.cell_widths[axis]
            offsets = self.subcell_offsets_soa[axis]
            if repeat_count > 1:
                offsets = np.repeat(offsets, repeat_count)
            # Broadcast (B, 1) + (1, samples_per_cell) directly into contiguous row
            axis_points = cell_starts[:, None] + offsets[None, :]
            coords_soa[axis] = axis_points.ravel()

        return coords_soa

    def sample_points(
        self,
        cell_indices: np.ndarray | Sequence[int],
        repeat_count: int = 1,
    ) -> np.ndarray:
        """Generate sub-cell center sample points in standard ``(M, dimension)`` layout."""
        return np.ascontiguousarray(self.sample_points_soa(cell_indices, repeat_count=repeat_count).T)

    def map_points_soa_to_cells(
        self,
        points_soa: np.ndarray,
        nan_policy: NanPolicy = "sink",
    ) -> np.ndarray:
        """Map SoA points of shape ``(dimension, M)`` to cell indices (``int32`` or ``int64``).

        Uses contiguous per-axis passes and inverse cell-width multiplication for peak speed.
        """
        if points_soa.ndim != 2 or points_soa.shape[0] != self.dimension:
            raise ValueError(
                f"Expected SoA points shape ({self.dimension}, M), got {points_soa.shape}."
            )
        num_points = points_soa.shape[1]
        index_dtype = np.int32 if self.num_states < (2 ** 31 - 1) else np.int64
        if num_points == 0:
            return np.empty((0,), dtype=index_dtype)

        finite_mask = np.isfinite(points_soa[0])
        for axis in range(1, self.dimension):
            finite_mask &= np.isfinite(points_soa[axis])

        if nan_policy == "raise" and not np.all(finite_mask):
            bad_count = int(np.sum(~finite_mask))
            raise FloatingPointError(
                f"{bad_count} trajectory points became NaN or Inf during integration. "
                "Reduce time_step, inspect the equations, or set nan_policy='sink'."
            )

        in_bounds = finite_mask
        for axis in range(self.dimension):
            coord = points_soa[axis]
            in_bounds &= (coord >= self.lower_bounds[axis]) & (coord < self.upper_bounds[axis])

        cell_indices = np.full(num_points, self.sink_index, dtype=index_dtype)
        if np.all(in_bounds):
            linear = np.zeros(num_points, dtype=index_dtype)
            for axis in range(self.dimension):
                axis_idx = np.floor(
                    (points_soa[axis] - self.lower_bounds[axis]) * self.inv_cell_widths[axis]
                ).astype(index_dtype)
                np.clip(axis_idx, 0, self.grid_shape[axis] - 1, out=axis_idx)
                stride = int(self.strides[axis])
                if stride != 1:
                    axis_idx *= stride
                linear += axis_idx
            return linear

        if np.any(in_bounds):
            valid_count = int(np.sum(in_bounds))
            linear = np.zeros(valid_count, dtype=index_dtype)
            for axis in range(self.dimension):
                coord = points_soa[axis][in_bounds]
                axis_idx = np.floor(
                    (coord - self.lower_bounds[axis]) * self.inv_cell_widths[axis]
                ).astype(index_dtype)
                np.clip(axis_idx, 0, self.grid_shape[axis] - 1, out=axis_idx)
                stride = int(self.strides[axis])
                if stride != 1:
                    axis_idx *= stride
                linear += axis_idx
            cell_indices[in_bounds] = linear

        return cell_indices

    def points_to_cells(
        self,
        points: np.ndarray,
        nan_policy: NanPolicy = "sink",
    ) -> np.ndarray:
        """Map ``(M, dimension)`` coordinates to cell indices (out-of-bounds -> ``sink_index``)."""
        array = np.asarray(points, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[1] != self.dimension:
            raise ValueError(
                f"Expected points shape (M, {self.dimension}), got {array.shape}."
            )
        return self.map_points_soa_to_cells(np.ascontiguousarray(array.T), nan_policy=nan_policy)

    def axis_centers(self, axis: int) -> np.ndarray:
        """Return 1D array of cell center coordinates along a single axis."""
        if not (0 <= axis < self.dimension):
            raise IndexError(f"axis {axis} out of range for dimension {self.dimension}.")
        return (
            self.lower_bounds[axis]
            + (np.arange(self.grid_shape[axis], dtype=np.float64) + 0.5) * self.cell_widths[axis]
        )

    def reshape_interior(self, values: np.ndarray) -> np.ndarray:
        """Reshape a length-``num_cells`` or length-``num_states`` vector into ``grid_shape``."""
        array = np.asarray(values)
        if array.shape == (self.num_states,):
            array = array[:-1]
        elif array.shape != (self.num_cells,):
            raise ValueError(
                f"Expected vector of length {self.num_cells} or {self.num_states}, got {array.shape}."
            )
        return array.reshape(self.grid_shape, order="C")
