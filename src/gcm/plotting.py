"""Matplotlib visualization utilities for qualitative and quantitative GCM analysis.

Replaces MATLAB's ``NEWplot.m`` and ``GRA.m`` with 1D, 2D (grid-rendered heatmaps
and manifold overlays), and 3D plots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .grid import CellSpace
from .qualitative import QualitativeResult
from .quantitative import compute_marginals, marginal_pdf


def _default_labels(dim: int, axis_labels: Sequence[str] | None) -> list[str]:
    if axis_labels is not None:
        if len(axis_labels) != dim:
            raise ValueError(f"Expected {dim} axis labels, got {len(axis_labels)}.")
        return list(axis_labels)
    return [f"$x_{i + 1}$" for i in range(dim)]


def _finalize_figure(fig: Figure, save_path: str | Path | None, show: bool) -> Figure:
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_marginals_1d(
    distribution: np.ndarray,
    cell_space: CellSpace,
    normalize_interior: bool = False,
    as_pdf: bool = False,
    axis_labels: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot 1D marginal probability distributions (or PDFs) along every state dimension."""
    d = cell_space.dimension
    labels = _default_labels(d, axis_labels)
    marginals = compute_marginals(
        distribution, cell_space, dims=1, normalize_interior=normalize_interior
    )

    fig, axes = plt.subplots(1, d, figsize=(5.0 * d, 4.0), squeeze=False)
    for i in range(d):
        ax = axes[0, i]
        x = cell_space.axis_centers(i)
        y = marginals[(i,)]
        if as_pdf:
            y = marginal_pdf(y, cell_space, (i,))
        ax.plot(x, y, linewidth=1.8, color="#1f77b4")
        ax.fill_between(x, 0.0, y, alpha=0.22, color="#1f77b4")
        ax.set_xlabel(labels[i])
        ax.set_ylabel("Probability Density" if as_pdf else "Probability Mass")
        ax.set_title(f"Marginal along {labels[i]}")
        ax.grid(True, linestyle="--", alpha=0.35)

    if title:
        fig.suptitle(title, y=1.02)
    return _finalize_figure(fig, save_path, show)


def plot_marginal_2d(
    distribution: np.ndarray,
    cell_space: CellSpace,
    axes_pair: tuple[int, int] = (0, 1),
    normalize_interior: bool = False,
    as_pdf: bool = False,
    log_scale: bool = False,
    axis_labels: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot a 2D joint marginal probability heatmap for a chosen pair of dimensions."""
    if cell_space.dimension < 2:
        raise ValueError("plot_marginal_2d requires a state space with dimension >= 2.")
    ax0, ax1 = axes_pair
    labels = _default_labels(cell_space.dimension, axis_labels)
    marginals = compute_marginals(
        distribution, cell_space, dims=[(ax0, ax1)], normalize_interior=normalize_interior
    )
    z = marginals[(ax0, ax1)]
    if as_pdf:
        z = marginal_pdf(z, cell_space, (ax0, ax1))

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    extent = [
        float(cell_space.low[ax0]),
        float(cell_space.high[ax0]),
        float(cell_space.low[ax1]),
        float(cell_space.high[ax1]),
    ]
    norm = None
    if log_scale:
        pos = z[z > 0]
        vmin = float(pos.min()) if pos.size > 0 else 1e-12
        vmax = float(z.max()) if z.max() > vmin else vmin * 10.0
        norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    im = ax.imshow(
        z.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
        norm=norm,
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Probability Density" if as_pdf else "Probability Mass")
    ax.set_xlabel(labels[ax0])
    ax.set_ylabel(labels[ax1])
    ax.set_title(title or f"2D Joint Marginal ({labels[ax0]}, {labels[ax1]})")
    return _finalize_figure(fig, save_path, show)


def plot_qualitative(
    qualitative: QualitativeResult,
    cell_space: CellSpace,
    axis_labels: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Figure:
    """Plot global dynamical structures (basins, boundaries, attractors, saddles, manifolds).

    Supports 1D, 2D, and 3D state spaces.
    """
    dim = cell_space.dimension
    labels = _default_labels(dim, axis_labels)

    if dim == 1:
        fig = _plot_qualitative_1d(qualitative, cell_space, labels)
    elif dim == 2:
        fig = _plot_qualitative_2d(qualitative, cell_space, labels)
    elif dim == 3:
        fig = _plot_qualitative_3d(qualitative, cell_space, labels)
    else:
        raise ValueError(f"plot_qualitative supports 1D, 2D, or 3D state spaces, got {dim}D.")

    if title:
        fig.suptitle(title, y=1.02)
    return _finalize_figure(fig, save_path, show)


def _plot_qualitative_1d(
    qual: QualitativeResult,
    cs: CellSpace,
    labels: list[str],
) -> Figure:
    fig, ax = plt.subplots(figsize=(8.0, 2.8))
    x_all = cs.axis_centers(0)
    palette = plt.get_cmap("tab10")

    if qual.trap_domain.size > 0:
        ax.scatter(x_all[qual.trap_domain], np.zeros(qual.trap_domain.size), c="#d3d3d3", s=18, label="Trap domain")

    for idx, exc in enumerate(qual.exclusive_domains):
        if exc.size > 0:
            ax.scatter(
                x_all[exc],
                np.zeros(exc.size),
                color=palette(idx % 10),
                s=22,
                alpha=0.75,
                label=f"Basin {idx + 1}",
            )

    if qual.boundary_cells.size > 0:
        ax.scatter(
            x_all[qual.boundary_cells],
            np.zeros(qual.boundary_cells.size),
            c="#222222",
            s=28,
            marker="|",
            label="Boundary",
        )

    if qual.attractor_cells.size > 0:
        ax.scatter(
            x_all[qual.attractor_cells],
            np.zeros(qual.attractor_cells.size),
            c="crimson",
            s=80,
            marker="*",
            zorder=5,
            label="Attractors (FIR)",
        )

    if qual.saddle_cells.size > 0:
        ax.scatter(
            x_all[qual.saddle_cells],
            np.zeros(qual.saddle_cells.size),
            c="darkorange",
            s=65,
            marker="x",
            linewidths=2.0,
            zorder=6,
            label="Saddles (SEC)",
        )

    ax.set_yticks([])
    ax.set_xlim(float(cs.low[0]), float(cs.high[0]))
    ax.set_xlabel(labels[0])
    ax.set_title("1D Basins of Attraction & Invariant Sets")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    return fig


def _plot_qualitative_2d(
    qual: QualitativeResult,
    cs: CellSpace,
    labels: list[str],
) -> Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    nx, ny = cs.large_cell_size
    extent = [float(cs.low[0]), float(cs.high[0]), float(cs.low[1]), float(cs.high[1])]

    # --- Panel 1: Per-attractor Basins + Boundaries + Trap Domain ---
    ax0 = axes[0]
    basin_rgb = np.ones((cs.num_cells, 3), dtype=np.float64) * 0.96  # background
    if qual.trap_domain.size > 0:
        basin_rgb[qual.trap_domain] = np.array([0.82, 0.82, 0.85])  # light gray

    palette = plt.get_cmap("tab10")
    for idx, exc in enumerate(qual.exclusive_domains):
        if exc.size > 0:
            basin_rgb[exc] = np.array(palette(idx % 10)[:3]) * 0.75 + 0.25

    if qual.boundary_cells.size > 0:
        basin_rgb[qual.boundary_cells] = np.array([0.18, 0.18, 0.18])  # dark boundary

    img0 = basin_rgb.reshape(nx, ny, 3).transpose(1, 0, 2)
    ax0.imshow(img0, origin="lower", extent=extent, aspect="auto", interpolation="nearest")

    if qual.attractor_cells.size > 0:
        pts = cs.cell_centers(qual.attractor_cells)
        ax0.scatter(pts[:, 0], pts[:, 1], c="crimson", s=10, label="Attractors (FIR)", zorder=4)
    if qual.saddle_cells.size > 0:
        pts = cs.cell_centers(qual.saddle_cells)
        ax0.scatter(pts[:, 0], pts[:, 1], c="gold", edgecolors="black", linewidths=0.5, s=22, marker="D", label="Saddles (SEC)", zorder=5)

    ax0.set_xlabel(labels[0])
    ax0.set_ylabel(labels[1])
    ax0.set_title(f"Basins of Attraction ({qual.num_attractors} attractors)")
    if qual.attractor_cells.size > 0 or qual.saddle_cells.size > 0:
        ax0.legend(loc="upper right", fontsize=8)

    # --- Panel 2: Overall Domain Union (D1) vs Trap Domain (trapD) ---
    ax1 = axes[1]
    dom_rgb = np.ones((cs.num_cells, 3), dtype=np.float64) * 0.96
    if qual.trap_domain.size > 0:
        dom_rgb[qual.trap_domain] = np.array([0.85, 0.72, 0.65])
    if qual.domain_union.size > 0:
        dom_rgb[qual.domain_union] = np.array([0.55, 0.78, 0.95])
    if qual.boundary_cells.size > 0:
        dom_rgb[qual.boundary_cells] = np.array([0.20, 0.20, 0.20])

    img1 = dom_rgb.reshape(nx, ny, 3).transpose(1, 0, 2)
    ax1.imshow(img1, origin="lower", extent=extent, aspect="auto", interpolation="nearest")
    if qual.attractor_cells.size > 0:
        pts = cs.cell_centers(qual.attractor_cells)
        ax1.scatter(pts[:, 0], pts[:, 1], c="crimson", s=8, label="Attractors (FIR)", zorder=4)
    ax1.set_xlabel(labels[0])
    ax1.set_ylabel(labels[1])
    ax1.set_title("Bounded Domain (D1) vs Trap Domain")
    if qual.attractor_cells.size > 0:
        ax1.legend(loc="upper right", fontsize=8)

    # --- Panel 3: Stable & Unstable Manifolds ---
    ax2 = axes[2]
    man_rgb = np.ones((cs.num_cells, 3), dtype=np.float64) * 0.98
    if qual.stable_manifold.size > 0:
        man_rgb[qual.stable_manifold] = np.array([0.25, 0.55, 0.85])
    if qual.unstable_manifold.size > 0:
        man_rgb[qual.unstable_manifold] = np.array([0.92, 0.45, 0.20])
    if qual.stable_manifold.size > 0 and qual.unstable_manifold.size > 0:
        both = np.intersect1d(qual.stable_manifold, qual.unstable_manifold)
        if both.size > 0:
            man_rgb[both] = np.array([0.55, 0.25, 0.70])

    img2 = man_rgb.reshape(nx, ny, 3).transpose(1, 0, 2)
    ax2.imshow(img2, origin="lower", extent=extent, aspect="auto", interpolation="nearest")
    if qual.attractor_cells.size > 0:
        pts = cs.cell_centers(qual.attractor_cells)
        ax2.scatter(pts[:, 0], pts[:, 1], c="crimson", s=10, label="Attractors (FIR)", zorder=4)
    if qual.saddle_cells.size > 0:
        pts = cs.cell_centers(qual.saddle_cells)
        ax2.scatter(pts[:, 0], pts[:, 1], c="gold", edgecolors="black", linewidths=0.5, s=24, marker="D", label="Saddles (SEC)", zorder=5)

    ax2.set_xlabel(labels[0])
    ax2.set_ylabel(labels[1])
    ax2.set_title("Stable (Blue) & Unstable (Orange) Manifolds")
    if qual.attractor_cells.size > 0 or qual.saddle_cells.size > 0:
        ax2.legend(loc="upper right", fontsize=8)

    return fig


def _plot_qualitative_3d(
    qual: QualitativeResult,
    cs: CellSpace,
    labels: list[str],
) -> Figure:
    fig = plt.figure(figsize=(13.0, 5.5))
    ax0 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1 = fig.add_subplot(1, 2, 2, projection="3d")

    def _scatter3(ax, cells: np.ndarray, **kwargs) -> None:
        if cells.size == 0:
            return
        pts = cs.cell_centers(cells)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], **kwargs)

    # Panel 1: Basins & Attractors
    _scatter3(ax0, qual.domain_union, c="#4a90d9", s=2, alpha=0.18, label="Basin (D1)")
    _scatter3(ax0, qual.trap_domain, c="#999999", s=1, alpha=0.08, label="Trap domain")
    _scatter3(ax0, qual.attractor_cells, c="crimson", s=12, alpha=0.95, label="Attractors (FIR)")
    ax0.set_xlabel(labels[0])
    ax0.set_ylabel(labels[1])
    ax0.set_zlabel(labels[2])
    ax0.set_title("3D Attractors & Basins")
    ax0.legend(loc="upper right", fontsize=8)

    # Panel 2: Manifolds & Saddles
    _scatter3(ax1, qual.stable_manifold, c="#2b6cb0", s=2, alpha=0.25, label="Stable manifold (SM)")
    _scatter3(ax1, qual.unstable_manifold, c="#e67e22", s=2, alpha=0.35, label="Unstable manifold (UM)")
    _scatter3(ax1, qual.attractor_cells, c="crimson", s=10, alpha=0.95, label="Attractors (FIR)")
    _scatter3(ax1, qual.saddle_cells, c="gold", edgecolors="black", s=18, alpha=1.0, label="Saddles (SEC)")
    ax1.set_xlabel(labels[0])
    ax1.set_ylabel(labels[1])
    ax1.set_zlabel(labels[2])
    ax1.set_title("3D Invariant Manifolds & Saddles")
    ax1.legend(loc="upper right", fontsize=8)

    return fig
