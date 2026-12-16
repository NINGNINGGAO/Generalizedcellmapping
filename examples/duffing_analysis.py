"""Forced Duffing oscillator example (equivalent to original MATLAB main.m + V1_tode.m)."""

import math
from pathlib import Path

from gcm import (
    GCMConfig,
    analyze_qualitative,
    build_gcm,
    duffing_oscillator,
    evolve_distribution,
    plot_marginals_1d,
    plot_qualitative,
)


def main() -> None:
    out_dir = Path("outputs/duffing")
    period = 2.0 * math.pi / 1.04

    config = GCMConfig(
        large_cell_size=(60, 60),
        small_cell_size=(3, 3),
        state_space=[(-10.0, 10.0), (-10.0, 10.0)],
        mode="ode",
        t0=0.0,
        step_size=0.05,
        mapping_time=period,
    )

    gcm_res = build_gcm(config, rhs=duffing_oscillator())
    print(f"Built Duffing GCM in {gcm_res.build_time_seconds:.3f}s (nnz={gcm_res.transition_matrix.nnz})")

    qual = analyze_qualitative(gcm_res.adjacency_matrix, sink_cell=gcm_res.sink_cell)
    print(qual.summary())

    quant = evolve_distribution(gcm_res.transition_matrix, steps=100)
    plot_qualitative(qual, gcm_res.cell_space, save_path=out_dir / "qualitative.png")
    plot_marginals_1d(quant.distribution, gcm_res.cell_space, save_path=out_dir / "marginals_1d.png")
    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
