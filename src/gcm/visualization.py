"""Matplotlib visualizations for topological structures, probability densities, and absorption maps."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .grid import CellGrid
from .markov import compute_marginals, marginal_density
from .topology import TopologyAnalysis


def _resolve_axis_names(dimension: int, axis_names: Sequence[str] | None) -> list[str]:
    if axis_names is not None:
        if len(axis_names) != dimension:
            raise ValueError(f"Expected {dimension} axis names, got {len(axis_names)}.")
        return list(axis_names)
    return [f"$x_{index + 1}$" for index in range(dimension)]


def _finalize_figure(fig: Figure, save_path: str | Path | None, show: bool) -> Figure:
    fig.tight_layout()
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_marginals_1d(
    probabilities: np.ndarray,
    cell_grid: CellGrid,
    normalize_interior: bool = False,
    as_density: bool = False,
    axis_names: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot 1D marginal probability distributions (or PDFs) along every state coordinate."""
    dimension = cell_grid.dimension
    labels = _resolve_axis_names(dimension, axis_names)
    marginals = compute_marginals(
        probabilities, cell_grid, dims=1, normalize_interior=normalize_interior
    )

    fig, axes_grid = plt.subplots(1, dimension, figsize=(5.0 * dimension, 4.0), squeeze=False)
    for axis_idx in range(dimension):
        axis = axes_grid[0, axis_idx]
        centers = cell_grid.axis_centers(axis_idx)
        values = marginals[(axis_idx,)]
        if as_density:
            values = marginal_density(values, cell_grid, (axis_idx,))
        axis.plot(centers, values, linewidth=1.8, color="#1f77b4")
        axis.fill_between(centers, 0.0, values, alpha=0.22, color="#1f77b4")
        axis.set_xlabel(labels[axis_idx])
        axis.set_ylabel("Probability Density" if as_density else "Probability Mass")
        axis.set_title(f"Marginal along {labels[axis_idx]}")
        axis.grid(True, linestyle="--", alpha=0.35)

    if title:
        fig.suptitle(title, y=1.02)
    return _finalize_figure(fig, save_path, show)


def plot_density_2d(
    probabilities: np.ndarray,
    cell_grid: CellGrid,
    axes_pair: tuple[int, int] = (0, 1),
    normalize_interior: bool = False,
    as_density: bool = False,
    log_scale: bool = False,
    axis_names: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot a 2D joint marginal probability heatmap for a chosen pair of state axes."""
    if cell_grid.dimension < 2:
        raise ValueError("plot_density_2d requires a state space with dimension >= 2.")
    axis_x, axis_y = axes_pair
    labels = _resolve_axis_names(cell_grid.dimension, axis_names)
    marginals = compute_marginals(
        probabilities, cell_grid, dims=[(axis_x, axis_y)], normalize_interior=normalize_interior
    )
    surface = marginals[(axis_x, axis_y)]
    if as_density:
        surface = marginal_density(surface, cell_grid, (axis_x, axis_y))

    fig, axis = plt.subplots(figsize=(6.0, 5.0))
    extent = [
        float(cell_grid.lower_bounds[axis_x]),
        float(cell_grid.upper_bounds[axis_x]),
        float(cell_grid.lower_bounds[axis_y]),
        float(cell_grid.upper_bounds[axis_y]),
    ]
    norm = None
    if log_scale:
        positive = surface[surface > 0.0]
        vmin = float(positive.min()) if positive.size > 0 else 1e-12
        vmax = float(surface.max()) if surface.max() > vmin else vmin * 10.0
        norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    image = axis.imshow(
        surface.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
        norm=norm,
        interpolation="nearest",
    )
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label("Probability Density" if as_density else "Probability Mass")
    axis.set_xlabel(labels[axis_x])
    axis.set_ylabel(labels[axis_y])
    axis.set_title(title or f"2D Joint Distribution ({labels[axis_x]}, {labels[axis_y]})")
    return _finalize_figure(fig, save_path, show)


def plot_absorption_2d(
    absorption: np.ndarray,
    cell_grid: CellGrid,
    group_index: int = 0,
    axis_names: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot the 2D absorption probability field for a chosen attractor (or sink ``-1``)."""
    if cell_grid.dimension != 2:
        raise ValueError(f"plot_absorption_2d requires a 2D state space, got {cell_grid.dimension}D.")

    labels = _resolve_axis_names(2, axis_names)
    field = cell_grid.reshape_interior(absorption[:, group_index])
    extent = [
        float(cell_grid.lower_bounds[0]),
        float(cell_grid.upper_bounds[0]),
        float(cell_grid.lower_bounds[1]),
        float(cell_grid.upper_bounds[1]),
    ]

    fig, axis = plt.subplots(figsize=(6.0, 5.0))
    image = axis.imshow(
        field.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label("Absorption Probability")
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    default_title = (
        "Escape Probability (Sink)"
        if group_index == -1 or group_index == absorption.shape[1] - 1
        else f"Absorption Probability to Attractor {group_index + 1}"
    )
    axis.set_title(title or default_title)
    return _finalize_figure(fig, save_path, show)


def plot_topology(
    topology: TopologyAnalysis,
    cell_grid: CellGrid,
    axis_names: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot global topological structures (basins, boundaries, attractors, saddles, manifolds)."""
    dimension = cell_grid.dimension
    labels = _resolve_axis_names(dimension, axis_names)

    if dimension == 1:
        fig = _plot_topology_1d(topology, cell_grid, labels)
    elif dimension == 2:
        fig = _plot_topology_2d(topology, cell_grid, labels)
    elif dimension == 3:
        fig = _plot_topology_3d(topology, cell_grid, labels)
    else:
        raise ValueError(f"plot_topology supports 1D, 2D, or 3D state spaces, got {dimension}D.")

    if title:
        fig.suptitle(title, y=1.02)
    return _finalize_figure(fig, save_path, show)


def _plot_topology_1d(
    topology: TopologyAnalysis,
    cell_grid: CellGrid,
    labels: list[str],
) -> Figure:
    fig, axis = plt.subplots(figsize=(8.0, 2.8))
    centers = cell_grid.axis_centers(0)
    palette = plt.get_cmap("tab10")

    if topology.escape_basin.size > 0:
        axis.scatter(
            centers[topology.escape_basin],
            np.zeros(topology.escape_basin.size),
            c="#d3d3d3",
            s=18,
            label="Escape basin",
        )

    for idx, exclusive in enumerate(topology.exclusive_basins):
        if exclusive.size > 0:
            axis.scatter(
                centers[exclusive],
                np.zeros(exclusive.size),
                color=palette(idx % 10),
                s=22,
                alpha=0.75,
                label=f"Basin {idx + 1}",
            )

    if topology.boundary_cells.size > 0:
        axis.scatter(
            centers[topology.boundary_cells],
            np.zeros(topology.boundary_cells.size),
            c="#222222",
            s=28,
            marker="|",
            label="Boundary",
        )

    if topology.attractor_cells.size > 0:
        axis.scatter(
            centers[topology.attractor_cells],
            np.zeros(topology.attractor_cells.size),
            c="crimson",
            s=80,
            marker="*",
            zorder=5,
            label="Attractors",
        )

    if topology.saddle_cells.size > 0:
        axis.scatter(
            centers[topology.saddle_cells],
            np.zeros(topology.saddle_cells.size),
            c="darkorange",
            s=65,
            marker="x",
            linewidths=2.0,
            zorder=6,
            label="Saddles",
        )

    axis.set_yticks([])
    axis.set_xlim(float(cell_grid.lower_bounds[0]), float(cell_grid.upper_bounds[0]))
    axis.set_xlabel(labels[0])
    axis.set_title("1D Basins of Attraction & Invariant Sets")
    axis.legend(loc="upper right", ncol=3, fontsize=8)
    axis.grid(True, axis="x", linestyle="--", alpha=0.35)
    return fig


def _plot_topology_2d(
    topology: TopologyAnalysis,
    cell_grid: CellGrid,
    labels: list[str],
) -> Figure:
    fig, panels = plt.subplots(1, 3, figsize=(16.5, 5.0))
    nx, ny = cell_grid.grid_shape
    extent = [
        float(cell_grid.lower_bounds[0]),
        float(cell_grid.upper_bounds[0]),
        float(cell_grid.lower_bounds[1]),
        float(cell_grid.upper_bounds[1]),
    ]

    attractor_coords = (
        cell_grid.cell_centers(topology.attractor_cells)
        if topology.attractor_cells.size > 0
        else None
    )
    saddle_coords = (
        cell_grid.cell_centers(topology.saddle_cells)
        if topology.saddle_cells.size > 0
        else None
    )

    # Panel 1: Per-attractor exclusive basins, boundaries, escape basin
    basin_panel = panels[0]
    basin_canvas = np.full((cell_grid.num_cells, 3), 0.96, dtype=np.float64)
    if topology.escape_basin.size > 0:
        basin_canvas[topology.escape_basin] = (0.82, 0.82, 0.85)
    palette = plt.get_cmap("tab10")
    for idx, exclusive in enumerate(topology.exclusive_basins):
        if exclusive.size > 0:
            basin_canvas[exclusive] = np.array(palette(idx % 10)[:3]) * 0.75 + 0.25
    if topology.boundary_cells.size > 0:
        basin_canvas[topology.boundary_cells] = (0.18, 0.18, 0.18)

    basin_panel.imshow(
        basin_canvas.reshape(nx, ny, 3).transpose(1, 0, 2),
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
    )
    if attractor_coords is not None:
        basin_panel.scatter(
            attractor_coords[:, 0], attractor_coords[:, 1], c="crimson", s=10, label="Attractors", zorder=4
        )
    if saddle_coords is not None:
        basin_panel.scatter(
            saddle_coords[:, 0],
            saddle_coords[:, 1],
            c="gold",
            edgecolors="black",
            linewidths=0.5,
            s=22,
            marker="D",
            label="Saddles",
            zorder=5,
        )
    basin_panel.set_xlabel(labels[0])
    basin_panel.set_ylabel(labels[1])
    basin_panel.set_title(f"Basins of Attraction ({topology.num_attractors} attractors)")
    if attractor_coords is not None or saddle_coords is not None:
        basin_panel.legend(loc="upper right", fontsize=8)

    # Panel 2: Bounded domain vs escape basin
    domain_panel = panels[1]
    domain_canvas = np.full((cell_grid.num_cells, 3), 0.96, dtype=np.float64)
    if topology.escape_basin.size > 0:
        domain_canvas[topology.escape_basin] = (0.85, 0.72, 0.65)
    if topology.bounded_domain.size > 0:
        domain_canvas[topology.bounded_domain] = (0.55, 0.78, 0.95)
    if topology.boundary_cells.size > 0:
        domain_canvas[topology.boundary_cells] = (0.20, 0.20, 0.20)

    domain_panel.imshow(
        domain_canvas.reshape(nx, ny, 3).transpose(1, 0, 2),
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
    )
    if attractor_coords is not None:
        domain_panel.scatter(
            attractor_coords[:, 0], attractor_coords[:, 1], c="crimson", s=8, label="Attractors", zorder=4
        )
        domain_panel.legend(loc="upper right", fontsize=8)
    domain_panel.set_xlabel(labels[0])
    domain_panel.set_ylabel(labels[1])
    domain_panel.set_title("Bounded Domain vs Escape Basin")

    # Panel 3: Stable & unstable manifolds of saddles
    manifold_panel = panels[2]
    manifold_canvas = np.full((cell_grid.num_cells, 3), 0.98, dtype=np.float64)
    if topology.stable_manifold_cells.size > 0:
        manifold_canvas[topology.stable_manifold_cells] = (0.25, 0.55, 0.85)
    if topology.unstable_manifold_cells.size > 0:
        manifold_canvas[topology.unstable_manifold_cells] = (0.92, 0.45, 0.20)
    if topology.stable_manifold_cells.size > 0 and topology.unstable_manifold_cells.size > 0:
        overlap = np.intersect1d(topology.stable_manifold_cells, topology.unstable_manifold_cells)
        if overlap.size > 0:
            manifold_canvas[overlap] = (0.55, 0.25, 0.70)

    manifold_panel.imshow(
        manifold_canvas.reshape(nx, ny, 3).transpose(1, 0, 2),
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
    )
    if attractor_coords is not None:
        manifold_panel.scatter(
            attractor_coords[:, 0], attractor_coords[:, 1], c="crimson", s=10, label="Attractors", zorder=4
        )
    if saddle_coords is not None:
        manifold_panel.scatter(
            saddle_coords[:, 0],
            saddle_coords[:, 1],
            c="gold",
            edgecolors="black",
            linewidths=0.5,
            s=24,
            marker="D",
            label="Saddles",
            zorder=5,
        )
    manifold_panel.set_xlabel(labels[0])
    manifold_panel.set_ylabel(labels[1])
    manifold_panel.set_title("Stable (Blue) & Unstable (Orange) Manifolds")
    if attractor_coords is not None or saddle_coords is not None:
        manifold_panel.legend(loc="upper right", fontsize=8)

    return fig


def _plot_topology_3d(
    topology: TopologyAnalysis,
    cell_grid: CellGrid,
    labels: list[str],
) -> Figure:
    fig = plt.figure(figsize=(13.0, 5.5))
    basin_panel = fig.add_subplot(1, 2, 1, projection="3d")
    manifold_panel = fig.add_subplot(1, 2, 2, projection="3d")

    def scatter_cells(axis, cells: np.ndarray, **kwargs) -> None:
        if cells.size == 0:
            return
        coords = cell_grid.cell_centers(cells)
        axis.scatter(coords[:, 0], coords[:, 1], coords[:, 2], **kwargs)

    scatter_cells(basin_panel, topology.bounded_domain, c="#4a90d9", s=2, alpha=0.18, label="Bounded domain")
    scatter_cells(basin_panel, topology.escape_basin, c="#999999", s=1, alpha=0.08, label="Escape basin")
    scatter_cells(basin_panel, topology.attractor_cells, c="crimson", s=12, alpha=0.95, label="Attractors")
    basin_panel.set_xlabel(labels[0])
    basin_panel.set_ylabel(labels[1])
    basin_panel.set_zlabel(labels[2])
    basin_panel.set_title("3D Attractors & Basins")
    basin_panel.legend(loc="upper right", fontsize=8)

    scatter_cells(manifold_panel, topology.stable_manifold_cells, c="#2b6cb0", s=2, alpha=0.25, label="Stable manifold")
    scatter_cells(manifold_panel, topology.unstable_manifold_cells, c="#e67e22", s=2, alpha=0.35, label="Unstable manifold")
    scatter_cells(manifold_panel, topology.attractor_cells, c="crimson", s=10, alpha=0.95, label="Attractors")
    scatter_cells(manifold_panel, topology.saddle_cells, c="gold", edgecolors="black", s=18, alpha=1.0, label="Saddles")
    manifold_panel.set_xlabel(labels[0])
    manifold_panel.set_ylabel(labels[1])
    manifold_panel.set_zlabel(labels[2])
    manifold_panel.set_title("3D Invariant Manifolds & Saddles")
    manifold_panel.legend(loc="upper right", fontsize=8)

    return fig
