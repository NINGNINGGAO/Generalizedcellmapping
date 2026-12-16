"""Forced Duffing oscillator analysis (equivalent to original MATLAB main.m + V1_tode.m)."""

from pathlib import Path

from gcm import CellMapping


def main() -> None:
    out_dir = Path("outputs/duffing")

    model = CellMapping.from_preset("duffing", grid_shape=60, subdivisions=3, n_workers=4)
    print(f"Built Duffing model in {model.build_seconds:.4f}s (nnz={model.transition_matrix.nnz:,})")

    topology = model.analyze_topology()
    print(topology.summary())

    evolution = model.evolve(steps=100)
    model.plot_topology(topology, save_path=out_dir / "topology.png")
    model.plot_marginals(evolution, save_path=out_dir / "marginals_1d.png")
    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
