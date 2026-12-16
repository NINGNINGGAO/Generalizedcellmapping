"""Command-line interface for Generalized Cell Mapping (``gcm``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .config import GCMConfig
from .mapping import build_gcm
from .qualitative import analyze_qualitative
from .quantitative import evolve_distribution
from .systems import BUILTIN_SYSTEMS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gcm",
        description="Generalized Cell Mapping (GCM) global analysis toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available built-in dynamical system presets.")

    run_p = sub.add_parser("run", help="Run GCM analysis on a built-in dynamical system.")
    run_p.add_argument("system", choices=sorted(BUILTIN_SYSTEMS.keys()), help="Built-in system name.")
    run_p.add_argument("--cells", type=int, nargs="+", help="Large cell grid size per dimension.")
    run_p.add_argument("--subcells", type=int, nargs="+", help="Small sub-cell grid size per dimension.")
    run_p.add_argument(
        "--bounds",
        type=float,
        nargs="+",
        help="Flat state space bounds: lo0 hi0 lo1 hi1 ...",
    )
    run_p.add_argument("--t0", type=float, default=0.0, help="Initial time t0 (default: 0.0).")
    run_p.add_argument("--step-size", type=float, help="Integration step size h.")
    run_p.add_argument("--mapping-time", type=float, help="One-step mapping time tau.")
    run_p.add_argument("--noise", type=float, help="SDE noise intensity D.")
    run_p.add_argument("--mc", type=int, help="Monte Carlo samples per sub-cell (SDE mode).")
    run_p.add_argument("--workers", type=int, default=1, help="Number of worker threads.")
    run_p.add_argument(
        "--backend",
        choices=["numpy", "torch", "cupy"],
        default="numpy",
        help="Computation backend (default: numpy).",
    )
    run_p.add_argument(
        "--analysis",
        choices=["both", "qualitative", "quantitative"],
        default="both",
        help="Analysis type to execute (default: both).",
    )
    run_p.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of Markov evolution steps for quantitative analysis.",
    )
    run_p.add_argument("--seed", type=int, default=None, help="Random seed for SDE mode.")
    run_p.add_argument("--output-dir", type=Path, help="Directory to save matrices and plots.")
    run_p.add_argument("--save-matrix", action="store_true", help="Save sparse transition matrix (.npz/.json).")
    run_p.add_argument("--plot", action="store_true", help="Generate and save visualization figures.")

    bench_p = sub.add_parser("benchmark", help="Run a quick performance benchmark on double_well.")
    bench_p.add_argument("--cells", type=int, nargs=2, default=[100, 100], help="2D grid size.")
    bench_p.add_argument("--subcells", type=int, nargs=2, default=[3, 3], help="2D subcell size.")
    bench_p.add_argument("--workers", type=int, default=1, help="Worker thread count.")

    return parser


def _cmd_list() -> int:
    print("Built-in dynamical systems:")
    for name, preset in BUILTIN_SYSTEMS.items():
        print(f"  {name:<16} [{preset.mode.upper()}, {preset.dimension}D]  {preset.description}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    preset = BUILTIN_SYSTEMS[args.system]

    large_cells = tuple(args.cells) if args.cells is not None else preset.default_large_cells
    small_cells = tuple(args.subcells) if args.subcells is not None else preset.default_small_cells
    bounds = args.bounds if args.bounds is not None else preset.default_state_space
    step_size = args.step_size if args.step_size is not None else preset.default_step_size
    mapping_time = args.mapping_time if args.mapping_time is not None else preset.default_mapping_time
    noise = args.noise if args.noise is not None else preset.default_noise_intensity
    mc = args.mc if args.mc is not None else preset.default_mc

    config = GCMConfig(
        large_cell_size=large_cells,
        small_cell_size=small_cells,
        state_space=bounds,
        mode=preset.mode,
        t0=args.t0,
        step_size=step_size,
        mapping_time=mapping_time,
        noise_intensity=noise,
        monte_carlo_simulations=mc,
        n_workers=args.workers,
        backend=args.backend,
        seed=args.seed,
    )

    rhs = preset.rhs_factory()
    diffusion = preset.diffusion_factory() if preset.diffusion_factory is not None else None

    result = build_gcm(config=config, rhs=rhs, diffusion=diffusion)
    print(
        f"Built GCM for '{preset.name}': {result.num_cells} cells, "
        f"nnz={result.transition_matrix.nnz}, time={result.build_time_seconds:.4f}s"
    )

    out_dir = args.output_dir or Path("outputs") / preset.name
    if args.save_matrix:
        npz_path, meta_path = result.save(out_dir / f"{preset.name}_gcm")
        print(f"Saved transition matrix: {npz_path} (+ {meta_path})")

    if args.analysis in ("both", "qualitative"):
        qual = analyze_qualitative(result.adjacency_matrix, sink_cell=result.sink_cell)
        print(qual.summary())
        if args.plot and result.cell_space.dimension in (1, 2, 3):
            import matplotlib.pyplot as plt
            from .plotting import plot_qualitative

            fig_path = out_dir / f"{preset.name}_qualitative.png"
            fig = plot_qualitative(qual, result.cell_space, save_path=fig_path)
            plt.close(fig)
            print(f"Saved qualitative plot: {fig_path}")

    if args.analysis in ("both", "quantitative"):
        quant = evolve_distribution(result.transition_matrix, steps=args.steps)
        print(
            f"Quantitative evolution ({quant.steps_executed} steps): "
            f"interior_prob={quant.interior_probability:.6f}, "
            f"sink_prob={quant.sink_probability:.6f}, l1_diff={quant.l1_diff:.3e}"
        )
        if args.plot:
            import matplotlib.pyplot as plt
            from .plotting import plot_marginal_2d, plot_marginals_1d

            fig1_path = out_dir / f"{preset.name}_marginals_1d.png"
            fig1 = plot_marginals_1d(quant.distribution, result.cell_space, save_path=fig1_path)
            plt.close(fig1)
            print(f"Saved 1D marginal plot: {fig1_path}")

            if result.cell_space.dimension >= 2:
                fig2_path = out_dir / f"{preset.name}_marginal_2d.png"
                fig2 = plot_marginal_2d(quant.distribution, result.cell_space, save_path=fig2_path)
                plt.close(fig2)
                print(f"Saved 2D marginal plot: {fig2_path}")

    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    preset = BUILTIN_SYSTEMS["double_well"]
    config = GCMConfig(
        large_cell_size=args.cells,
        small_cell_size=args.subcells,
        state_space=preset.default_state_space,
        mode="ode",
        step_size=0.05,
        mapping_time=1.0,
        n_workers=args.workers,
    )
    res = build_gcm(config=config, rhs=preset.rhs_factory())
    qual = analyze_qualitative(res.adjacency_matrix, sink_cell=res.sink_cell)
    quant = evolve_distribution(res.transition_matrix, steps=100)

    total_trajectories = config.num_cells * config.samples_per_cell
    print(f"Benchmark: double_well {tuple(args.cells)} x {tuple(args.subcells)} ({total_trajectories:,} trajectories)")
    print(f"  Build transition matrix : {res.build_time_seconds:.4f}s (nnz={res.transition_matrix.nnz:,})")
    print(f"  Qualitative SCC + DAG   : {qual.analysis_time_seconds:.4f}s (attractors={qual.num_attractors}, saddles={qual.num_saddles})")
    print(f"  Quantitative 100 steps  : interior={quant.interior_probability:.4f}, sink={quant.sink_probability:.4f}")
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
