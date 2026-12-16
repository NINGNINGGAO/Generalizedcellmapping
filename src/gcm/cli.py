"""Ergonomic command-line interface (``gcm``) for Generalized Cell Mapping."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from .dynamics import SYSTEM_REGISTRY, get_system
from .model import CellMapping


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gcm",
        description="Generalized Cell Mapping (GCM) global dynamical systems analysis toolkit.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="List available built-in dynamical system presets.")

    run_parser = subparsers.add_parser(
        "run",
        help="Run GCM analysis on a built-in preset or JSON experiment config.",
    )
    run_parser.add_argument(
        "system",
        nargs="?",
        choices=sorted(SYSTEM_REGISTRY.keys()),
        help="Built-in system preset name (optional if specified inside --config).",
    )
    run_parser.add_argument(
        "--config",
        type=Path,
        help="Optional JSON experiment configuration file.",
    )
    run_parser.add_argument(
        "--grid",
        type=int,
        nargs="+",
        help="Grid shape per axis, or a single integer broadcast to all axes (e.g. --grid 80).",
    )
    run_parser.add_argument(
        "--subdivisions",
        type=int,
        nargs="+",
        help="Sub-cell divisions per axis, or a single integer broadcast to all axes (e.g. --subdivisions 3).",
    )
    run_parser.add_argument(
        "--bounds",
        type=float,
        nargs="+",
        help="Flat state-space bounds: lo0 hi0 lo1 hi1 ...",
    )
    run_parser.add_argument("--initial-time", type=float, help="Initial time t0.")
    run_parser.add_argument("--time-step", type=float, help="Integration time step dt.")
    run_parser.add_argument("--mapping-time", type=float, help="One-step mapping duration tau.")
    run_parser.add_argument("--noise", type=float, help="SDE noise intensity D.")
    run_parser.add_argument("--mc", type=int, help="Monte Carlo samples per sub-cell (SDE mode).")
    run_parser.add_argument("--workers", type=int, help="Worker thread count (default: 1).")
    run_parser.add_argument(
        "--backend",
        choices=["numpy", "torch", "cupy"],
        help="Computation backend (default: numpy).",
    )
    run_parser.add_argument(
        "--analysis",
        choices=["both", "topology", "markov"],
        default="both",
        help="Analysis type to execute (default: both).",
    )
    run_parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of Markov evolution steps (default: 100).",
    )
    run_parser.add_argument("--seed", type=int, help="Random seed for reproducible SDE runs.")
    run_parser.add_argument("--output-dir", type=Path, help="Directory for saved matrices and plots.")
    run_parser.add_argument("--save", action="store_true", help="Save transition matrix (.npz/.json).")
    run_parser.add_argument("--plot", action="store_true", help="Generate and save visualization figures.")

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Benchmark transition matrix build, topological analysis, Markov evolution, and absorption solve.",
    )
    bench_parser.add_argument(
        "--grid",
        type=int,
        nargs="+",
        default=[200, 200],
        help="2D grid shape (default: 200 200).",
    )
    bench_parser.add_argument(
        "--subdivisions",
        type=int,
        nargs="+",
        default=[3, 3],
        help="2D sub-cell subdivisions (default: 3 3).",
    )
    bench_parser.add_argument("--workers", type=int, default=4, help="Worker thread count (default: 4).")

    return parser


def _cmd_list() -> int:
    print("Built-in dynamical system presets:")
    for name in sorted(SYSTEM_REGISTRY.keys()):
        system = get_system(name)
        print(
            f"  {name:<16} [{system.mode.upper():<3}, {system.dimension}D]  "
            f"default grid={system.default_grid_shape}  {system.description}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    file_cfg: dict[str, Any] = {}
    if args.config is not None:
        file_cfg = json.loads(args.config.read_text(encoding="utf-8"))

    system_name = args.system or file_cfg.get("system")
    if not system_name:
        raise SystemExit("Error: provide a system name or specify 'system' inside --config.")

    overrides: dict[str, Any] = {}
    field_map = {
        "grid_shape": args.grid if args.grid is not None else file_cfg.get("grid_shape"),
        "subdivisions": (
            args.subdivisions if args.subdivisions is not None else file_cfg.get("subdivisions")
        ),
        "bounds": args.bounds if args.bounds is not None else file_cfg.get("bounds"),
        "initial_time": (
            args.initial_time if args.initial_time is not None else file_cfg.get("initial_time")
        ),
        "time_step": args.time_step if args.time_step is not None else file_cfg.get("time_step"),
        "mapping_time": (
            args.mapping_time if args.mapping_time is not None else file_cfg.get("mapping_time")
        ),
        "noise_intensity": (
            args.noise if args.noise is not None else file_cfg.get("noise_intensity")
        ),
        "monte_carlo_samples": (
            args.mc if args.mc is not None else file_cfg.get("monte_carlo_samples")
        ),
        "n_workers": args.workers if args.workers is not None else file_cfg.get("n_workers", 1),
        "backend": args.backend if args.backend is not None else file_cfg.get("backend", "numpy"),
        "seed": args.seed if args.seed is not None else file_cfg.get("seed"),
    }
    for key, value in field_map.items():
        if value is not None:
            overrides[key] = value

    model = CellMapping.from_preset(system_name, **overrides)
    print(
        f"Built CellMapping for '{system_name}': {model.num_cells:,} cells, "
        f"nnz={model.transition_matrix.nnz:,}, time={model.build_seconds:.4f}s"
    )

    out_dir = args.output_dir or Path(file_cfg.get("output_dir", Path("outputs") / system_name))
    if args.save or file_cfg.get("save", False):
        matrix_path, meta_path = model.save(out_dir / f"{system_name}_gcm")
        print(f"Saved transition model: {matrix_path} (+ {meta_path})")

    analysis_mode = args.analysis or file_cfg.get("analysis", "both")
    do_plot = args.plot or bool(file_cfg.get("plot", False))

    if analysis_mode in ("both", "topology"):
        topology = model.analyze_topology()
        print(topology.summary())
        if do_plot and model.dimension in (1, 2, 3):
            import matplotlib.pyplot as plt

            fig_path = out_dir / f"{system_name}_topology.png"
            fig = model.plot_topology(topology, save_path=fig_path)
            plt.close(fig)
            print(f"Saved topology plot: {fig_path}")

    if analysis_mode in ("both", "markov"):
        steps = args.steps if args.steps is not None else int(file_cfg.get("steps", 100))
        evolution = model.evolve(steps=steps)
        print(
            f"Markov evolution ({evolution.steps_executed} steps): "
            f"interior={evolution.interior_probability:.6f}, "
            f"escape={evolution.escape_probability:.6f}, l1_change={evolution.l1_change:.3e}"
        )
        if do_plot:
            import matplotlib.pyplot as plt

            fig1_path = out_dir / f"{system_name}_marginals_1d.png"
            fig1 = model.plot_marginals(evolution, save_path=fig1_path)
            plt.close(fig1)
            print(f"Saved 1D marginal plot: {fig1_path}")

            if model.dimension >= 2:
                fig2_path = out_dir / f"{system_name}_density_2d.png"
                fig2 = model.plot_density_2d(evolution, save_path=fig2_path)
                plt.close(fig2)
                print(f"Saved 2D density plot: {fig2_path}")

    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    model = CellMapping.from_preset(
        "double_well",
        grid_shape=args.grid,
        subdivisions=args.subdivisions,
        n_workers=args.workers,
    )
    topology = model.analyze_topology()

    t_markov = time.perf_counter()
    evolution = model.evolve(steps=100)
    markov_seconds = time.perf_counter() - t_markov

    t_absorb = time.perf_counter()
    _ = model.absorption_probabilities(topology)
    absorb_seconds = time.perf_counter() - t_absorb

    total_trajectories = model.num_cells * model.config.samples_per_cell
    print(
        f"Benchmark: double_well grid={model.cell_grid.grid_shape} x "
        f"subdivisions={model.cell_grid.subdivisions} "
        f"({total_trajectories:,} trajectories, workers={args.workers})"
    )
    print(f"  Build transition matrix : {model.build_seconds:.4f}s (nnz={model.transition_matrix.nnz:,})")
    print(
        f"  Topological SCC + DAG   : {topology.elapsed_seconds:.4f}s "
        f"(attractors={topology.num_attractors}, saddles={topology.num_saddles}, "
        f"boundary={topology.boundary_cells.size:,})"
    )
    print(
        f"  Markov evolve (100)     : {markov_seconds:.4f}s "
        f"(interior={evolution.interior_probability:.4f}, escape={evolution.escape_probability:.4f})"
    )
    print(f"  Absorption linear solve : {absorb_seconds:.4f}s")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list()
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
