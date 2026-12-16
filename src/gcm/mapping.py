"""Memory-chunked, vectorized construction of Generalized Cell Mapping transition matrices.

Replaces MATLAB's ``V1_MAT.m``, ``V2_MAT.m``, ``V1_GPU_MAT.m``, ``V2_GPU_MAT.m``, and ``gnn.m``.
Eliminates dynamic ``eval`` variables and ``unique(..., 'rows')`` bottlenecks by building
per-batch compressed CSR blocks and stacking them directly.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import scipy.sparse as sp

from .config import GCMConfig
from .grid import CellSpace
from .integrators import integrate_map, integrate_ode, integrate_sde
from .systems import DiffusionField, VectorField


@dataclass
class GCMResult:
    """Container for a constructed Generalized Cell Mapping."""

    cell_space: CellSpace
    config: GCMConfig
    transition_matrix: sp.csr_matrix  # P (CMQmat): row-stochastic, shape (N+1, N+1)
    adjacency_matrix: sp.csr_matrix   # A (CMQ): binary digraph, shape (N+1, N+1)
    build_time_seconds: float

    @property
    def num_cells(self) -> int:
        return self.cell_space.num_cells

    @property
    def sink_cell(self) -> int:
        return self.cell_space.sink_cell

    def save(self, prefix: str | Path) -> tuple[Path, Path]:
        """Save transition matrix (.npz) and metadata (.json) to disk."""
        base = Path(prefix)
        base.parent.mkdir(parents=True, exist_ok=True)
        npz_path = base.with_suffix(".npz")
        meta_path = base.with_suffix(".json")

        sp.save_npz(npz_path, self.transition_matrix)
        metadata = {
            "large_cell_size": list(self.config.large_cell_tuple),
            "small_cell_size": list(self.config.small_cell_tuple),
            "state_space": [list(b) for b in self.config.bounds],
            "mode": self.config.mode,
            "t0": self.config.t0,
            "step_size": self.config.step_size,
            "mapping_time": self.config.mapping_time,
            "map_steps": self.config.map_steps,
            "noise_intensity": self.config.noise_intensity,
            "monte_carlo_simulations": self.config.monte_carlo_simulations,
            "integrator": self.config.resolved_integrator,
            "build_time_seconds": self.build_time_seconds,
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return npz_path, meta_path

    @classmethod
    def load(cls, prefix: str | Path) -> GCMResult:
        """Load a previously saved ``GCMResult`` from ``<prefix>.npz`` and ``<prefix>.json``."""
        base = Path(prefix)
        npz_path = base.with_suffix(".npz")
        meta_path = base.with_suffix(".json")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        config = GCMConfig(
            large_cell_size=meta["large_cell_size"],
            small_cell_size=meta["small_cell_size"],
            state_space=meta["state_space"],
            mode=meta["mode"],
            t0=meta["t0"],
            step_size=meta["step_size"],
            mapping_time=meta["mapping_time"],
            map_steps=meta.get("map_steps", 1),
            noise_intensity=meta["noise_intensity"],
            monte_carlo_simulations=meta["monte_carlo_simulations"],
            integrator=meta.get("integrator"),
        )
        cell_space = CellSpace.from_config(config)
        transition_matrix = sp.load_npz(npz_path).tocsr()
        adjacency_matrix = _binary_adjacency_from_csr(transition_matrix)
        return cls(
            cell_space=cell_space,
            config=config,
            transition_matrix=transition_matrix,
            adjacency_matrix=adjacency_matrix,
            build_time_seconds=float(meta.get("build_time_seconds", 0.0)),
        )


def _binary_adjacency_from_csr(matrix: sp.csr_matrix) -> sp.csr_matrix:
    """Construct binary adjacency matrix sharing the sparsity pattern of a CSR transition matrix."""
    return sp.csr_matrix(
        (
            np.ones(matrix.nnz, dtype=np.int8),
            matrix.indices.copy(),
            matrix.indptr.copy(),
        ),
        shape=matrix.shape,
    )


class GCMBuilder:
    """Builder for one-step Generalized Cell Mapping transition & adjacency matrices."""

    def __init__(
        self,
        config: GCMConfig,
        rhs: VectorField,
        diffusion: DiffusionField | None = None,
    ) -> None:
        self.config = config
        self.cell_space = CellSpace.from_config(config)
        self.rhs = rhs
        self.diffusion = diffusion

    def _process_batch(
        self,
        start_cell: int,
        end_cell: int,
        rng: np.random.Generator | None,
    ) -> sp.csr_matrix:
        cfg = self.config
        cs = self.cell_space
        batch_cells = np.arange(start_cell, end_cell, dtype=np.int64)
        n_batch = batch_cells.size
        samples_per_cell = cfg.samples_per_cell

        pts = cs.sample_points(batch_cells)  # (B * S, d)
        if cfg.monte_carlo_simulations > 1:
            pts = np.repeat(pts, cfg.monte_carlo_simulations, axis=0)  # (B * S * MC, d)

        if cfg.mode == "ode":
            image_pts = integrate_ode(
                y0=pts,
                rhs=self.rhs,
                t0=cfg.t0,
                mapping_time=cfg.mapping_time,
                step_size=cfg.step_size,
                method=cfg.resolved_integrator,
                backend=cfg.backend,
            )
        elif cfg.mode == "sde":
            image_pts = integrate_sde(
                y0=pts,
                drift=self.rhs,
                diffusion=self.diffusion,
                t0=cfg.t0,
                mapping_time=cfg.mapping_time,
                step_size=cfg.step_size,
                noise_intensity=cfg.noise_intensity,
                method=cfg.resolved_integrator,
                rng=rng,
                backend=cfg.backend,
            )
        else:
            image_pts = integrate_map(
                y0=pts,
                map_fn=self.rhs,
                t0=cfg.t0,
                steps=cfg.map_steps,
                backend=cfg.backend,
            )

        target_cells = cs.points_to_cells(image_pts, nan_policy=cfg.nan_policy)

        local_rows = np.repeat(np.arange(n_batch, dtype=np.int32), samples_per_cell)
        weights = np.full(n_batch * samples_per_cell, 1.0 / samples_per_cell, dtype=np.float64)
        block = sp.csr_matrix((weights, (local_rows, target_cells)), shape=(n_batch, cs.num_states))
        block.sum_duplicates()
        return block

    def build(
        self,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> GCMResult:
        """Compute the full one-step transition probability and binary adjacency matrices."""
        t_start = time.perf_counter()
        cfg = self.config
        cs = self.cell_space
        batch_size = cfg.effective_batch_size

        ranges = [
            (start, min(start + batch_size, cs.num_cells))
            for start in range(0, cs.num_cells, batch_size)
        ]

        # Deterministic per-batch RNG streams for reproducible parallel SDE runs
        if cfg.mode == "sde":
            seed_seq = np.random.SeedSequence(cfg.seed)
            batch_rngs: list[np.random.Generator | None] = [
                np.random.default_rng(child) for child in seed_seq.spawn(len(ranges))
            ]
        else:
            batch_rngs = [None] * len(ranges)

        n_batches = len(ranges)
        if cfg.n_workers > 1 and n_batches > 1 and cfg.backend == "numpy":
            blocks: list[sp.csr_matrix | None] = [None] * n_batches
            completed = 0
            with ThreadPoolExecutor(max_workers=cfg.n_workers) as pool:
                futures = {
                    pool.submit(self._process_batch, s, e, rng): idx
                    for idx, ((s, e), rng) in enumerate(zip(ranges, batch_rngs))
                }
                for fut, idx in list(futures.items()):
                    blocks[idx] = fut.result()
                    completed += 1
                    if progress_callback is not None:
                        progress_callback(completed, n_batches)
            csr_blocks = [b for b in blocks if b is not None]
        else:
            csr_blocks = []
            for idx, ((s, e), rng) in enumerate(zip(ranges, batch_rngs), start=1):
                csr_blocks.append(self._process_batch(s, e, rng))
                if progress_callback is not None:
                    progress_callback(idx, n_batches)

        # Append absorbing sink/trap cell row: P[sink, sink] = 1.0
        sink_block = sp.csr_matrix(
            (np.array([1.0], dtype=np.float64), (np.array([0], dtype=np.int32), np.array([cs.sink_cell], dtype=np.int64))),
            shape=(1, cs.num_states),
        )
        csr_blocks.append(sink_block)

        transition_matrix = sp.vstack(csr_blocks, format="csr")
        transition_matrix.sort_indices()
        adjacency_matrix = _binary_adjacency_from_csr(transition_matrix)

        elapsed = time.perf_counter() - t_start
        return GCMResult(
            cell_space=cs,
            config=cfg,
            transition_matrix=transition_matrix,
            adjacency_matrix=adjacency_matrix,
            build_time_seconds=elapsed,
        )


def build_gcm(
    config: GCMConfig,
    rhs: VectorField,
    diffusion: DiffusionField | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> GCMResult:
    """Convenience functional entry point for constructing a Generalized Cell Mapping."""
    return GCMBuilder(config=config, rhs=rhs, diffusion=diffusion).build(
        progress_callback=progress_callback
    )
