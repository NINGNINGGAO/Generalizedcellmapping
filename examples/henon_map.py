"""2D discrete Hénon map chaotic attractor and basin of attraction analysis."""

from pathlib import Path

from gcm import CellMapping, henon_map


def main() -> None:
    out_dir = Path("outputs/henon")

    model = CellMapping.from_map(
        henon_map(a=1.2, b=0.3),
        grid_shape=100,
        subdivisions=3,
        n_workers=4,
    )
    topology = model.analyze_topology()
    print(topology.summary())

    model.plot_topology(
        topology,
        title="Hénon Map (a=1.2, b=0.3)",
        save_path=out_dir / "topology.png",
    )
    print(f"Saved plot to {out_dir / 'topology.png'}")


if __name__ == "__main__":
    main()
