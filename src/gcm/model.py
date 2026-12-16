"""Core Generalized Cell Mapping model, configuration, and direct CSR transition builder."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import scipy.sparse as sp

from .dynamics import (
    DynamicalSystem,
    DynamicsMode,
    SoAKernel,
    VectorField,
    get_system,
)
from .grid import CellGrid, NanPolicy, normalize_bounds, normalize_shape
from .integrators import (
    ComputeBackend,
    IntegrationMethod,
    compute_step_schedule,
    integrate_map_soa,
    integrate_ode_soa,
    integrate_sde_soa,
)
from .markov import (
    DistributionEvolution,
    compute_absorption_probabilities,
    compute_marginals,
    compute_stationary_distribution,
    evolve_distribution,
)
from .topology import TopologyAnalysis, analyze_topology

_DEFAULT_TRAJECTORIES_PER_BATCH = 32_768


@dataclass
class MappingConfig:
    """Validated configuration for constructing a Generalized Cell Mapping.

    Supports scalar broadcasting for ``grid_shape`` and ``subdivisions`` (e.g.,
    ``grid_shape=80`` expands to ``(80, 80)`` for a 2D state space).
    """

    bounds: Any
    grid_shape: int | Sequence[int]
    subdivisions: int | Sequence[int] = 2
    mode: DynamicsMode = "ode"
    initial_time: float = 0.0
    time_step: float = 0.05
    mapping_time: float = 1.0
    map_steps: int = 1
    noise_intensity: float = 0.0
    monte_carlo_samples: int = 1
    integrator: IntegrationMethod | None = None
    batch_size: int | None = None
    nan_policy: NanPolicy = "sink"
    n_workers: int = 1
    backend: ComputeBackend = "numpy"
    seed: int | None = None

    def __post_init__(self) -> None:
        self.bounds = normalize_bounds(self.bounds)
        dimension = len(self.bounds)
        self.grid_shape = normalize_shape(self.grid_shape, dimension, "grid_shape")
        self.subdivisions = normalize_shape(self.subdivisions, dimension, "subdivisions")

        if self.mode not in ("ode", "sde", "map"):
            raise ValueError(f"mode must be 'ode', 'sde', or 'map', got {self.mode!r}.")
        if not math.isfinite(self.initial_time):
            raise ValueError(f"initial_time must be finite, got {self.initial_time}.")

        if self.mode in ("ode", "sde"):
            if not math.isfinite(self.time_step) or self.time_step <= 0.0:
                raise ValueError(f"time_step must be > 0, got {self.time_step}.")
            if not math.isfinite(self.mapping_time) or self.mapping_time <= 0.0:
                raise ValueError(f"mapping_time must be > 0, got {self.mapping_time}.")
        else:
            if self.map_steps <= 0:
                raise ValueError(f"map_steps must be >= 1 for discrete maps, got {self.map_steps}.")

        if not math.isfinite(self.noise_intensity) or self.noise_intensity < 0.0:
            raise ValueError(f"noise_intensity must be >= 0, got {self.noise_intensity}.")
        if self.monte_carlo_samples <= 0:
            raise ValueError(
                f"monte_carlo_samples must be >= 1, got {self.monte_carlo_samples}."
            )

        if self.mode == "ode":
            if self.noise_intensity != 0.0:
                raise ValueError(
                    "Deterministic 'ode' mode requires noise_intensity == 0.0; "
                    "use mode='sde' for stochastic systems."
                )
            if self.monte_carlo_samples != 1:
                raise ValueError("Deterministic 'ode' mode requires monte_carlo_samples == 1.")

        if self.integrator is None:
            self.integrator = "srk4" if self.mode == "sde" else "rk4"
        else:
            valid_ode = {"rk4", "heun", "euler"}
            valid_sde = {"euler_maruyama", "srk4"}
            if self.mode == "ode" and self.integrator not in valid_ode:
                raise ValueError(
                    f"Integrator {self.integrator!r} is invalid for mode='ode'. "
                    f"Choose from {sorted(valid_ode)}."
                )
            if self.mode == "sde" and self.integrator not in valid_sde:
                raise ValueError(
                    f"Integrator {self.integrator!r} is invalid for mode='sde'. "
                    f"Choose from {sorted(valid_sde)}."
                )

        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0 when specified, got {self.batch_size}.")
        if self.nan_policy not in ("sink", "raise"):
            raise ValueError(f"nan_policy must be 'sink' or 'raise', got {self.nan_policy!r}.")
        if self.n_workers <= 0:
            raise ValueError(f"n_workers must be >= 1, got {self.n_workers}.")
        if self.backend not in ("numpy", "torch", "cupy"):
            raise ValueError(f"backend must be 'numpy', 'torch', or 'cupy', got {self.backend!r}.")

    @property
    def dimension(self) -> int:
        return len(self.bounds)

    @property
    def num_cells(self) -> int:
        return math.prod(self.grid_shape)

    @property
    def subcells_per_cell(self) -> int:
        return math.prod(self.subdivisions)

    @property
    def samples_per_cell(self) -> int:
        return self.subcells_per_cell * self.monte_carlo_samples

    @property
    def integration_steps(self) -> int:
        if self.mode == "map":
            return self.map_steps
        return compute_step_schedule(self.mapping_time, self.time_step).total_steps

    @property
    def resolved_batch_size(self) -> int:
        """Cache-friendly number of cells processed per vectorized batch."""
        if self.batch_size is not None:
            return min(self.batch_size, self.num_cells)
        cache_target = max(1, _DEFAULT_TRAJECTORIES_PER_BATCH // self.samples_per_cell)
        if self.n_workers > 1:
            # Ensure enough chunks to keep all worker threads balanced
            parallel_target = max(1, math.ceil(self.num_cells / (self.n_workers * 2)))
            return min(cache_target, parallel_target, self.num_cells)
        return min(cache_target, self.num_cells)


def _binary_adjacency_from_csr(matrix: sp.csr_matrix) -> sp.csr_matrix:
    """Create a binary int8 adjacency matrix sharing the exact sparsity pattern of a CSR matrix."""
    return sp.csr_matrix(
        (
            np.ones(matrix.nnz, dtype=np.int8),
            matrix.indices.copy(),
            matrix.indptr.copy(),
        ),
        shape=matrix.shape,
        copy=False,
    )


def _concat_csr_blocks_with_sink(
    blocks: list[sp.csr_matrix],
    num_states: int,
    sink_index: int,
) -> sp.csr_matrix:
    """Assemble disjoint row-ordered CSR blocks + absorbing sink row in one O(nnz) pass."""
    total_nnz = sum(block.nnz for block in blocks) + 1
    index_dtype = np.int32 if num_states < (2 ** 31 - 1) else np.int64
    ptr_dtype = np.int32 if total_nnz < (2 ** 31 - 1) else np.int64

    data = np.empty(total_nnz, dtype=np.float64)
    indices = np.empty(total_nnz, dtype=index_dtype)
    indptr = np.empty(num_states + 1, dtype=ptr_dtype)

    row_cursor = 0
    nnz_cursor = 0
    indptr[0] = 0

    for block in blocks:
        block_rows = block.shape[0]
        block_nnz = block.nnz
        if block_nnz > 0:
            data[nnz_cursor : nnz_cursor + block_nnz] = block.data
            indices[nnz_cursor : nnz_cursor + block_nnz] = block.indices
        indptr[row_cursor + 1 : row_cursor + block_rows + 1] = block.indptr[1:] + nnz_cursor
        row_cursor += block_rows
        nnz_cursor += block_nnz

    # Final row: absorbing sink cell P[sink, sink] = 1.0
    data[nnz_cursor] = 1.0
    indices[nnz_cursor] = sink_index
    indptr[num_states] = nnz_cursor + 1

    matrix = sp.csr_matrix((data, indices, indptr), shape=(num_states, num_states), copy=False)
    matrix.has_sorted_indices = True
    matrix.has_canonical_format = True
    return matrix


class CellMapping:
    """High-level Generalized Cell Mapping model with unified construction, analysis, and plotting."""

    def __init__(
        self,
        cell_grid: CellGrid,
        config: MappingConfig,
        transition_matrix: sp.csr_matrix,
        adjacency_matrix: sp.csr_matrix,
        build_seconds: float = 0.0,
        axis_names: Sequence[str] | None = None,
        system_name: str | None = None,
    ) -> None:
        self.cell_grid = cell_grid
        self.config = config
        self.transition_matrix = transition_matrix
        self.adjacency_matrix = adjacency_matrix
        self.build_seconds = build_seconds
        self.axis_names: tuple[str, ...] = (
            tuple(axis_names)
            if axis_names is not None and len(axis_names) == cell_grid.dimension
            else tuple(f"$x_{index + 1}$" for index in range(cell_grid.dimension))
        )
        self.system_name = system_name or "custom"
        self._cached_topology: TopologyAnalysis | None = None

    @property
    def num_cells(self) -> int:
        return self.cell_grid.num_cells

    @property
    def sink_index(self) -> int:
        return self.cell_grid.sink_index

    @property
    def dimension(self) -> int:
        return self.cell_grid.dimension

    # --- Ergonomic Factory Constructors ---

    @classmethod
    def from_ode(
        cls,
        vector_field: VectorField | DynamicalSystem,
        bounds: Any | None = None,
        grid_shape: int | Sequence[int] | None = None,
        subdivisions: int | Sequence[int] | None = None,
        mapping_time: float | None = None,
        time_step: float | None = None,
        initial_time: float = 0.0,
        integrator: IntegrationMethod = "rk4",
        n_workers: int = 1,
        batch_size: int | None = None,
        nan_policy: NanPolicy = "sink",
        backend: ComputeBackend = "numpy",
        axis_names: Sequence[str] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> CellMapping:
        """Build a Generalized Cell Mapping for an ODE system."""
        if isinstance(vector_field, DynamicalSystem):
            return cls.from_system(
                vector_field,
                bounds=bounds,
                grid_shape=grid_shape,
                subdivisions=subdivisions,
                mapping_time=mapping_time,
                time_step=time_step,
                initial_time=initial_time,
                integrator=integrator,
                n_workers=n_workers,
                batch_size=batch_size,
                nan_policy=nan_policy,
                backend=backend,
                progress_callback=progress_callback,
            )

        if bounds is None or grid_shape is None:
            raise ValueError("bounds and grid_shape are required when passing a raw callable.")

        config = MappingConfig(
            bounds=bounds,
            grid_shape=grid_shape,
            subdivisions=2 if subdivisions is None else subdivisions,
            mode="ode",
            initial_time=initial_time,
            time_step=0.05 if time_step is None else time_step,
            mapping_time=1.0 if mapping_time is None else mapping_time,
            integrator=integrator,
            batch_size=batch_size,
            nan_policy=nan_policy,
            n_workers=n_workers,
            backend=backend,
        )
        return build_cell_mapping(
            config=config,
            vector_field=vector_field,
            axis_names=axis_names,
            progress_callback=progress_callback,
        )

    @classmethod
    def from_sde(
        cls,
        drift: VectorField | DynamicalSystem,
        bounds: Any | None = None,
        grid_shape: int | Sequence[int] | None = None,
        diffusion: VectorField | None = None,
        subdivisions: int | Sequence[int] | None = None,
        mapping_time: float | None = None,
        time_step: float | None = None,
        noise_intensity: float | None = None,
        monte_carlo_samples: int | None = None,
        initial_time: float = 0.0,
        integrator: IntegrationMethod = "srk4",
        seed: int | None = None,
        n_workers: int = 1,
        batch_size: int | None = None,
        nan_policy: NanPolicy = "sink",
        backend: ComputeBackend = "numpy",
        axis_names: Sequence[str] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> CellMapping:
        """Build a Generalized Cell Mapping for an SDE system."""
        if isinstance(drift, DynamicalSystem):
            return cls.from_system(
                drift,
                bounds=bounds,
                grid_shape=grid_shape,
                subdivisions=subdivisions,
                mapping_time=mapping_time,
                time_step=time_step,
                noise_intensity=noise_intensity,
                monte_carlo_samples=monte_carlo_samples,
                initial_time=initial_time,
                integrator=integrator,
                seed=seed,
                n_workers=n_workers,
                batch_size=batch_size,
                nan_policy=nan_policy,
                backend=backend,
                mode_override="sde",
                diffusion_override=diffusion,
                progress_callback=progress_callback,
            )

        if bounds is None or grid_shape is None:
            raise ValueError("bounds and grid_shape are required when passing a raw callable.")

        config = MappingConfig(
            bounds=bounds,
            grid_shape=grid_shape,
            subdivisions=2 if subdivisions is None else subdivisions,
            mode="sde",
            initial_time=initial_time,
            time_step=0.02 if time_step is None else time_step,
            mapping_time=0.5 if mapping_time is None else mapping_time,
            noise_intensity=0.1 if noise_intensity is None else noise_intensity,
            monte_carlo_samples=4 if monte_carlo_samples is None else monte_carlo_samples,
            integrator=integrator,
            batch_size=batch_size,
            nan_policy=nan_policy,
            n_workers=n_workers,
            backend=backend,
            seed=seed,
        )
        return build_cell_mapping(
            config=config,
            vector_field=drift,
            diffusion_field=diffusion,
            axis_names=axis_names,
            progress_callback=progress_callback,
        )

    @classmethod
    def from_map(
        cls,
        map_function: VectorField | DynamicalSystem,
        bounds: Any | None = None,
        grid_shape: int | Sequence[int] | None = None,
        subdivisions: int | Sequence[int] | None = None,
        map_steps: int = 1,
        initial_time: float = 0.0,
        n_workers: int = 1,
        batch_size: int | None = None,
        nan_policy: NanPolicy = "sink",
        backend: ComputeBackend = "numpy",
        axis_names: Sequence[str] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> CellMapping:
        """Build a Generalized Cell Mapping for a discrete-time dynamical map."""
        if isinstance(map_function, DynamicalSystem):
            return cls.from_system(
                map_function,
                bounds=bounds,
                grid_shape=grid_shape,
                subdivisions=subdivisions,
                map_steps=map_steps,
                initial_time=initial_time,
                n_workers=n_workers,
                batch_size=batch_size,
                nan_policy=nan_policy,
                backend=backend,
                progress_callback=progress_callback,
            )

        if bounds is None or grid_shape is None:
            raise ValueError("bounds and grid_shape are required when passing a raw callable.")

        config = MappingConfig(
            bounds=bounds,
            grid_shape=grid_shape,
            subdivisions=3 if subdivisions is None else subdivisions,
            mode="map",
            initial_time=initial_time,
            map_steps=map_steps,
            batch_size=batch_size,
            nan_policy=nan_policy,
            n_workers=n_workers,
            backend=backend,
        )
        return build_cell_mapping(
            config=config,
            vector_field=map_function,
            axis_names=axis_names,
            progress_callback=progress_callback,
        )

    @classmethod
    def from_system(
        cls,
        system: DynamicalSystem,
        *,
        bounds: Any | None = None,
        grid_shape: int | Sequence[int] | None = None,
        subdivisions: int | Sequence[int] | None = None,
        mapping_time: float | None = None,
        time_step: float | None = None,
        map_steps: int | None = None,
        noise_intensity: float | None = None,
        monte_carlo_samples: int | None = None,
        initial_time: float = 0.0,
        integrator: IntegrationMethod | None = None,
        seed: int | None = None,
        n_workers: int = 1,
        batch_size: int | None = None,
        nan_policy: NanPolicy = "sink",
        backend: ComputeBackend = "numpy",
        mode_override: DynamicsMode | None = None,
        diffusion_override: VectorField | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> CellMapping:
        """Build a Generalized Cell Mapping from a :class:`DynamicalSystem` specification."""
        resolved_mode = mode_override or system.mode
        config = MappingConfig(
            bounds=system.default_bounds if bounds is None else bounds,
            grid_shape=system.default_grid_shape if grid_shape is None else grid_shape,
            subdivisions=system.default_subdivisions if subdivisions is None else subdivisions,
            mode=resolved_mode,
            initial_time=initial_time,
            time_step=system.default_time_step if time_step is None else time_step,
            mapping_time=system.default_mapping_time if mapping_time is None else mapping_time,
            map_steps=system.default_map_steps if map_steps is None else map_steps,
            noise_intensity=(
                system.default_noise_intensity if noise_intensity is None else noise_intensity
            ),
            monte_carlo_samples=(
                system.default_monte_carlo_samples
                if monte_carlo_samples is None
                else monte_carlo_samples
            ),
            integrator=integrator,
            batch_size=batch_size,
            nan_policy=nan_policy,
            n_workers=n_workers,
            backend=backend,
            seed=seed,
        )
        return build_cell_mapping(
            config=config,
            vector_field=system.vector_field,
            diffusion_field=(
                diffusion_override if diffusion_override is not None else system.diffusion_field
            ),
            vector_field_soa=system.vector_field_soa,
            diffusion_field_soa=(
                None if diffusion_override is not None else system.diffusion_field_soa
            ),
            axis_names=system.resolved_axis_names(),
            system_name=system.name,
            progress_callback=progress_callback,
        )

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> CellMapping:
        """One-line constructor for any built-in system preset in ``SYSTEM_REGISTRY``."""
        return cls.from_system(get_system(preset_name), **overrides)

    # --- Analysis Methods ---

    def analyze_topology(self, use_cache: bool = True) -> TopologyAnalysis:
        """Compute (or return cached) global topological structures of the cell mapping."""
        if use_cache and self._cached_topology is not None:
            return self._cached_topology
        topology = analyze_topology(self.adjacency_matrix, sink_index=self.sink_index)
        self._cached_topology = topology
        return topology

    def evolve(
        self,
        steps: int = 100,
        initial_cells: Sequence[int] | np.ndarray | None = None,
        initial_distribution: np.ndarray | None = None,
        tol: float | None = None,
        include_sink_in_uniform: bool = False,
    ) -> DistributionEvolution:
        """Evolve a probability distribution under the Markov chain for ``steps`` iterations."""
        return evolve_distribution(
            transition_matrix=self.transition_matrix,
            steps=steps,
            initial_cells=initial_cells,
            initial_distribution=initial_distribution,
            tol=tol,
            include_sink_in_uniform=include_sink_in_uniform,
        )

    def stationary_distribution(
        self,
        max_steps: int = 1000,
        tol: float = 1e-9,
        initial_cells: Sequence[int] | np.ndarray | None = None,
    ) -> DistributionEvolution:
        """Compute the stationary/invariant probability distribution via power iteration."""
        return compute_stationary_distribution(
            transition_matrix=self.transition_matrix,
            max_steps=max_steps,
            tol=tol,
            initial_cells=initial_cells,
        )

    def marginals(
        self,
        evolution: DistributionEvolution | np.ndarray,
        dims: int | Iterable[tuple[int, ...]] = 1,
        normalize_interior: bool = False,
    ) -> dict[tuple[int, ...], np.ndarray]:
        """Compute marginal probability distributions from an evolution result or probability vector."""
        probabilities = (
            evolution.probabilities if isinstance(evolution, DistributionEvolution) else evolution
        )
        return compute_marginals(
            probabilities=probabilities,
            cell_grid=self.cell_grid,
            dims=dims,
            normalize_interior=normalize_interior,
        )

    def absorption_probabilities(
        self,
        topology: TopologyAnalysis | None = None,
        max_iter: int = 2000,
        tol: float = 1e-8,
    ) -> np.ndarray:
        """Compute exact absorption probability of every cell into each attractor or sink."""
        resolved_topology = topology if topology is not None else self.analyze_topology()
        return compute_absorption_probabilities(
            transition_matrix=self.transition_matrix,
            topology=resolved_topology,
            max_iter=max_iter,
            tol=tol,
        )

    # --- Visualization Helpers (lazy-imported so non-plotting workflows stay instant) ---

    def plot_topology(
        self,
        topology: TopologyAnalysis | None = None,
        title: str | None = None,
        save_path: str | Path | None = None,
        show: bool = False,
    ) -> Any:
        from .visualization import plot_topology

        resolved = topology if topology is not None else self.analyze_topology()
        return plot_topology(
            topology=resolved,
            cell_grid=self.cell_grid,
            axis_names=self.axis_names,
            title=title,
            save_path=save_path,
            show=show,
        )

    def plot_marginals(
        self,
        evolution: DistributionEvolution | np.ndarray,
        normalize_interior: bool = False,
        as_density: bool = False,
        title: str | None = None,
        save_path: str | Path | None = None,
        show: bool = False,
    ) -> Any:
        from .visualization import plot_marginals_1d

        probabilities = (
            evolution.probabilities if isinstance(evolution, DistributionEvolution) else evolution
        )
        return plot_marginals_1d(
            probabilities=probabilities,
            cell_grid=self.cell_grid,
            normalize_interior=normalize_interior,
            as_density=as_density,
            axis_names=self.axis_names,
            title=title,
            save_path=save_path,
            show=show,
        )

    def plot_density_2d(
        self,
        evolution: DistributionEvolution | np.ndarray,
        axes_pair: tuple[int, int] = (0, 1),
        normalize_interior: bool = False,
        as_density: bool = False,
        log_scale: bool = False,
        title: str | None = None,
        save_path: str | Path | None = None,
        show: bool = False,
    ) -> Any:
        from .visualization import plot_density_2d

        probabilities = (
            evolution.probabilities if isinstance(evolution, DistributionEvolution) else evolution
        )
        return plot_density_2d(
            probabilities=probabilities,
            cell_grid=self.cell_grid,
            axes_pair=axes_pair,
            normalize_interior=normalize_interior,
            as_density=as_density,
            log_scale=log_scale,
            axis_names=self.axis_names,
            title=title,
            save_path=save_path,
            show=show,
        )

    def plot_absorption_2d(
        self,
        absorption: np.ndarray | None = None,
        topology: TopologyAnalysis | None = None,
        group_index: int = 0,
        title: str | None = None,
        save_path: str | Path | None = None,
        show: bool = False,
    ) -> Any:
        from .visualization import plot_absorption_2d

        resolved_topology = topology if topology is not None else self.analyze_topology()
        resolved_absorption = (
            absorption
            if absorption is not None
            else self.absorption_probabilities(resolved_topology)
        )
        return plot_absorption_2d(
            absorption=resolved_absorption,
            cell_grid=self.cell_grid,
            group_index=group_index,
            axis_names=self.axis_names,
            title=title,
            save_path=save_path,
            show=show,
        )

    # --- Persistence ---

    def save(self, prefix: str | Path) -> tuple[Path, Path]:
        """Save sparse transition matrix (``.npz``) and metadata (``.json``)."""
        base = Path(prefix)
        base.parent.mkdir(parents=True, exist_ok=True)
        matrix_path = base.with_suffix(".npz")
        meta_path = base.with_suffix(".json")

        sp.save_npz(matrix_path, self.transition_matrix)
        metadata = {
            "system_name": self.system_name,
            "axis_names": list(self.axis_names),
            "bounds": [list(pair) for pair in self.config.bounds],
            "grid_shape": list(self.config.grid_shape),
            "subdivisions": list(self.config.subdivisions),
            "mode": self.config.mode,
            "initial_time": self.config.initial_time,
            "time_step": self.config.time_step,
            "mapping_time": self.config.mapping_time,
            "map_steps": self.config.map_steps,
            "noise_intensity": self.config.noise_intensity,
            "monte_carlo_samples": self.config.monte_carlo_samples,
            "integrator": self.config.integrator,
            "build_seconds": self.build_seconds,
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return matrix_path, meta_path

    @classmethod
    def load(cls, prefix: str | Path) -> CellMapping:
        """Load a previously saved :class:`CellMapping` from ``<prefix>.npz`` and ``<prefix>.json``."""
        base = Path(prefix)
        matrix_path = base.with_suffix(".npz")
        meta_path = base.with_suffix(".json")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        config = MappingConfig(
            bounds=meta["bounds"],
            grid_shape=meta["grid_shape"],
            subdivisions=meta["subdivisions"],
            mode=meta["mode"],
            initial_time=meta["initial_time"],
            time_step=meta["time_step"],
            mapping_time=meta["mapping_time"],
            map_steps=meta.get("map_steps", 1),
            noise_intensity=meta["noise_intensity"],
            monte_carlo_samples=meta["monte_carlo_samples"],
            integrator=meta.get("integrator"),
        )
        cell_grid = CellGrid(
            bounds=config.bounds,
            grid_shape=config.grid_shape,
            subdivisions=config.subdivisions,
        )
        transition_matrix = sp.load_npz(matrix_path).tocsr()
        adjacency_matrix = _binary_adjacency_from_csr(transition_matrix)
        return cls(
            cell_grid=cell_grid,
            config=config,
            transition_matrix=transition_matrix,
            adjacency_matrix=adjacency_matrix,
            build_seconds=float(meta.get("build_seconds", 0.0)),
            axis_names=meta.get("axis_names"),
            system_name=meta.get("system_name"),
        )


def build_cell_mapping(
    config: MappingConfig,
    vector_field: VectorField,
    diffusion_field: VectorField | None = None,
    vector_field_soa: SoAKernel | None = None,
    diffusion_field_soa: SoAKernel | None = None,
    axis_names: Sequence[str] | None = None,
    system_name: str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> CellMapping:
    """Build a :class:`CellMapping` using SoA vectorized integration and direct CSR assembly."""
    start_time = time.perf_counter()
    cell_grid = CellGrid(
        bounds=config.bounds,
        grid_shape=config.grid_shape,
        subdivisions=config.subdivisions,
    )

    batch_size = config.resolved_batch_size
    ranges = [
        (start, min(start + batch_size, cell_grid.num_cells))
        for start in range(0, cell_grid.num_cells, batch_size)
    ]

    if config.mode == "sde":
        seed_seq = np.random.SeedSequence(config.seed)
        batch_rngs: list[np.random.Generator | None] = [
            np.random.default_rng(child) for child in seed_seq.spawn(len(ranges))
        ]
    else:
        batch_rngs = [None] * len(ranges)

    samples_per_cell = config.samples_per_cell
    sample_weight = 1.0 / samples_per_cell

    def build_batch(
        start_cell: int,
        end_cell: int,
        rng: np.random.Generator | None,
    ) -> sp.csr_matrix:
        batch_cells = np.arange(start_cell, end_cell, dtype=np.int64)
        batch_len = batch_cells.size

        points_soa = cell_grid.sample_points_soa(
            batch_cells, repeat_count=config.monte_carlo_samples
        )

        if config.mode == "ode":
            mapped_soa = integrate_ode_soa(
                initial_states_soa=points_soa,
                rhs=vector_field,
                initial_time=config.initial_time,
                mapping_time=config.mapping_time,
                time_step=config.time_step,
                method=config.integrator or "rk4",
                rhs_soa=vector_field_soa,
                backend=config.backend,
            )
        elif config.mode == "sde":
            mapped_soa = integrate_sde_soa(
                initial_states_soa=points_soa,
                drift=vector_field,
                diffusion=diffusion_field,
                initial_time=config.initial_time,
                mapping_time=config.mapping_time,
                time_step=config.time_step,
                noise_intensity=config.noise_intensity,
                method=config.integrator or "srk4",
                rng=rng,
                drift_soa=vector_field_soa,
                diffusion_soa=diffusion_field_soa,
                backend=config.backend,
            )
        else:
            mapped_soa = integrate_map_soa(
                initial_states_soa=points_soa,
                map_function=vector_field,
                initial_time=config.initial_time,
                map_steps=config.map_steps,
                map_soa=vector_field_soa,
                backend=config.backend,
            )

        target_cells = cell_grid.map_points_soa_to_cells(mapped_soa, nan_policy=config.nan_policy)

        # Direct CSR construction: each row has exactly `samples_per_cell` contiguous entries
        indptr = np.arange(0, (batch_len + 1) * samples_per_cell, samples_per_cell, dtype=np.int32)
        weights = np.full(batch_len * samples_per_cell, sample_weight, dtype=np.float64)
        block = sp.csr_matrix(
            (weights, target_cells, indptr),
            shape=(batch_len, cell_grid.num_states),
            copy=False,
        )
        block.sum_duplicates()
        return block

    num_batches = len(ranges)
    if config.n_workers > 1 and num_batches > 1 and config.backend == "numpy":
        blocks_ordered: list[sp.csr_matrix | None] = [None] * num_batches
        completed = 0
        with ThreadPoolExecutor(max_workers=config.n_workers) as executor:
            futures = [
                (idx, executor.submit(build_batch, start, end, rng))
                for idx, ((start, end), rng) in enumerate(zip(ranges, batch_rngs))
            ]
            for idx, future in futures:
                blocks_ordered[idx] = future.result()
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, num_batches)
        csr_blocks = [block for block in blocks_ordered if block is not None]
    else:
        csr_blocks = []
        for batch_num, ((start, end), rng) in enumerate(zip(ranges, batch_rngs), start=1):
            csr_blocks.append(build_batch(start, end, rng))
            if progress_callback is not None:
                progress_callback(batch_num, num_batches)

    transition_matrix = _concat_csr_blocks_with_sink(
        csr_blocks, num_states=cell_grid.num_states, sink_index=cell_grid.sink_index
    )
    adjacency_matrix = _binary_adjacency_from_csr(transition_matrix)
    elapsed = time.perf_counter() - start_time

    return CellMapping(
        cell_grid=cell_grid,
        config=config,
        transition_matrix=transition_matrix,
        adjacency_matrix=adjacency_matrix,
        build_seconds=elapsed,
        axis_names=axis_names,
        system_name=system_name,
    )
