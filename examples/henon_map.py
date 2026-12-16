"""2D discrete Hénon map strange attractor and basin of attraction analysis."""

from pathlib import Path

from gcm import (
    GCMConfig,
    analyze_qualitative,
    build_gcm,
    henon_map,
    plot_qualitative,
)


def main() -> None:
    out_dir = Path("outputs/henon")

    config = GCMConfig(
        large_cell_size=(100, 100),
        small_cell_size=(3, 3),
        state_space=[(-2.0, 2.0), (-2.0, 2.0)],
        mode="map",
        map_steps=1,
    )

    # a=1.2, b=0.3 exhibits a closed chaotic attractor well separated from the basin boundary
    # (near the boundary crisis at a=1.4, finite cell sizes turn the attractor into a leaky saddle).
    gcm_res = build_gcm(config, rhs=henon_map(a=1.2, b=0.3))
    qual = analyze_qualitative(gcm_res.adjacency_matrix, sink_cell=gcm_res.sink_cell)
    print(qual.summary())

    plot_qualitative(
        qual,
        gcm_res.cell_space,
        title="Hénon Map (a=1.2, b=0.3)",
        save_path=out_dir / "qualitative.png",
    )
    print(f"Saved plot to {out_dir / 'qualitative.png'}")


if __name__ == "__main__":
    main()
