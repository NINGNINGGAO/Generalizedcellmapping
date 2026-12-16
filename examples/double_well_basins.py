"""Global qualitative & absorption analysis of the 2D double-well Duffing oscillator."""

from pathlib import Path

from gcm import (
    GCMConfig,
    absorption_probabilities,
    analyze_qualitative,
    build_gcm,
    double_well_duffing,
    evolve_distribution,
    plot_marginal_2d,
    plot_marginals_1d,
    plot_qualitative,
)


def main() -> None:
    out_dir = Path("outputs/double_well")

    config = GCMConfig(
        large_cell_size=(80, 80),
        small_cell_size=(3, 3),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="ode",
        step_size=0.05,
        mapping_time=1.0,
    )

    gcm_res = build_gcm(config, rhs=double_well_duffing(damping=0.25))
    qual = analyze_qualitative(gcm_res.adjacency_matrix, sink_cell=gcm_res.sink_cell)
    print(qual.summary())

    # Exact absorption probabilities for boundary cells
    abs_probs = absorption_probabilities(gcm_res.transition_matrix, qual)
    if qual.boundary_cells.size > 0:
        sample = qual.boundary_cells[:5]
        print("\nSample boundary cell absorption probabilities (attractors..., sink):")
        for cid in sample:
            print(f"  cell {cid}: {abs_probs[cid].round(3)}")

    quant = evolve_distribution(gcm_res.transition_matrix, steps=80, tol=1e-9)
    print(
        f"\nStationary evolution: steps={quant.steps_executed}, converged={quant.converged}, "
        f"interior={quant.interior_probability:.4f}, sink={quant.sink_probability:.4f}"
    )

    plot_qualitative(
        qual,
        gcm_res.cell_space,
        title="Double-Well Duffing Oscillator — Global Topology",
        save_path=out_dir / "qualitative.png",
    )
    plot_marginals_1d(
        quant.distribution,
        gcm_res.cell_space,
        normalize_interior=True,
        as_pdf=True,
        save_path=out_dir / "marginals_1d.png",
    )
    plot_marginal_2d(
        quant.distribution,
        gcm_res.cell_space,
        normalize_interior=True,
        save_path=out_dir / "marginal_2d.png",
    )
    print(f"\nSaved plots to {out_dir}")


if __name__ == "__main__":
    main()
