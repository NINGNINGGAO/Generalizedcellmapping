"""Global topology, absorption probabilities, and stationary density of the double-well oscillator."""

from pathlib import Path

from gcm import CellMapping


def main() -> None:
    out_dir = Path("outputs/double_well")

    model = CellMapping.from_preset("double_well", grid_shape=80, subdivisions=3, n_workers=4)
    print(f"Built double-well model in {model.build_seconds:.4f}s (nnz={model.transition_matrix.nnz:,})")

    topology = model.analyze_topology()
    print(topology.summary())

    absorption = model.absorption_probabilities(topology)
    if topology.boundary_cells.size > 0:
        print("\nSample boundary cell absorption probabilities (attractors..., escape):")
        for cell_id in topology.boundary_cells[:5]:
            print(f"  cell {cell_id}: {absorption[cell_id].round(3)}")

    evolution = model.evolve(steps=80, tol=1e-9)
    print(
        f"\nEvolution: steps={evolution.steps_executed}, converged={evolution.converged}, "
        f"interior={evolution.interior_probability:.4f}, escape={evolution.escape_probability:.4f}"
    )

    model.plot_topology(
        topology,
        title="Double-Well Duffing Oscillator — Global Topology",
        save_path=out_dir / "topology.png",
    )
    model.plot_absorption_2d(
        absorption,
        group_index=0,
        save_path=out_dir / "absorption_attractor1.png",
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
