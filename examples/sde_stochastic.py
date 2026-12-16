"""Stochastic nonlinear oscillator SDE analysis (equivalent to MATLAB V2_MAT / V2_GPU_tode)."""

from pathlib import Path

from gcm import CellMapping


def main() -> None:
    out_dir = Path("outputs/fractional_sde")

    model = CellMapping.from_preset(
        "fractional_sde",
        grid_shape=50,
        subdivisions=2,
        noise_intensity=0.1,
        monte_carlo_samples=4,
        seed=42,
        n_workers=4,
    )
    print(f"Built SDE model in {model.build_seconds:.4f}s (nnz={model.transition_matrix.nnz:,})")

    evolution = model.evolve(steps=100, tol=1e-7)
    print(
        f"Evolution: steps={evolution.steps_executed}, "
        f"interior={evolution.interior_probability:.4f}, "
        f"escape={evolution.escape_probability:.4f}"
    )

    model.plot_marginals(
        evolution,
        normalize_interior=True,
        as_density=True,
        save_path=out_dir / "marginals_1d.png",
    )
    model.plot_density_2d(
        evolution,
        normalize_interior=True,
        save_path=out_dir / "density_2d.png",
    )
    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
