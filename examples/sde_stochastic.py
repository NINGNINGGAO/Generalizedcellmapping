"""Stochastic nonlinear oscillator SDE example (equivalent to MATLAB V2_MAT / V2_GPU_tode)."""

from pathlib import Path

from gcm import (
    GCMConfig,
    build_gcm,
    evolve_distribution,
    fractional_oscillator,
    fractional_oscillator_diffusion,
    plot_marginal_2d,
    plot_marginals_1d,
)


def main() -> None:
    out_dir = Path("outputs/fractional_sde")

    config = GCMConfig(
        large_cell_size=(50, 50),
        small_cell_size=(2, 2),
        state_space=[(-3.0, 3.0), (-3.0, 3.0)],
        mode="sde",
        step_size=0.02,
        mapping_time=0.5,
        noise_intensity=0.1,
        monte_carlo_simulations=4,
        integrator="srk4",
        seed=42,
    )

    gcm_res = build_gcm(
        config,
        rhs=fractional_oscillator(),
        diffusion=fractional_oscillator_diffusion(),
    )
    print(f"Built SDE GCM in {gcm_res.build_time_seconds:.3f}s (nnz={gcm_res.transition_matrix.nnz})")

    quant = evolve_distribution(gcm_res.transition_matrix, steps=100, tol=1e-7)
    print(
        f"Evolution: steps={quant.steps_executed}, interior={quant.interior_probability:.4f}, "
        f"sink={quant.sink_probability:.4f}"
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
    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
