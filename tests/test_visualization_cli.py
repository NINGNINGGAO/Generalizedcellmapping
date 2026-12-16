"""Smoke tests for 1D/2D/3D Matplotlib visualizations and ergonomic CLI commands."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gcm import CellMapping
from gcm.cli import main as cli_main


def test_plotting_1d_2d_3d_and_absorption(tmp_path: Path) -> None:
    # 1D
    m1 = CellMapping.from_preset("bistable_1d", grid_shape=21, subdivisions=2)
    ev1 = m1.evolve(steps=20)
    plt.close(m1.plot_topology(save_path=tmp_path / "topo_1d.png"))
    plt.close(m1.plot_marginals(ev1, save_path=tmp_path / "marg_1d.png"))
    assert (tmp_path / "topo_1d.png").stat().st_size > 0
    assert (tmp_path / "marg_1d.png").stat().st_size > 0

    # 2D (including absorption probability heatmap)
    m2 = CellMapping.from_preset("double_well", grid_shape=15, subdivisions=2, mapping_time=0.5)
    ev2 = m2.evolve(steps=20)
    plt.close(m2.plot_topology(save_path=tmp_path / "topo_2d.png"))
    plt.close(m2.plot_density_2d(ev2, save_path=tmp_path / "dens_2d.png"))
    plt.close(m2.plot_absorption_2d(group_index=0, save_path=tmp_path / "abs_2d.png"))
    assert (tmp_path / "topo_2d.png").stat().st_size > 0
    assert (tmp_path / "dens_2d.png").stat().st_size > 0
    assert (tmp_path / "abs_2d.png").stat().st_size > 0

    # 3D
    m3 = CellMapping.from_preset("lorenz", grid_shape=6, subdivisions=2, mapping_time=0.1)
    plt.close(m3.plot_topology(save_path=tmp_path / "topo_3d.png"))
    assert (tmp_path / "topo_3d.png").stat().st_size > 0


def test_cli_list_run_config_and_benchmark(tmp_path: Path) -> None:
    assert cli_main(["list"]) == 0
    assert (
        cli_main(
            [
                "run",
                "bistable_1d",
                "--grid",
                "21",
                "--subdivisions",
                "2",
                "--steps",
                "20",
                "--output-dir",
                str(tmp_path / "cli_out"),
                "--save",
                "--plot",
            ]
        )
        == 0
    )
    assert (tmp_path / "cli_out" / "bistable_1d_gcm.npz").exists()
    assert (tmp_path / "cli_out" / "bistable_1d_topology.png").exists()
    assert (tmp_path / "cli_out" / "bistable_1d_marginals_1d.png").exists()

    # JSON config-driven run
    cfg_path = tmp_path / "experiment.json"
    cfg_path.write_text(
        json.dumps(
            {
                "system": "double_well",
                "grid_shape": 15,
                "subdivisions": 2,
                "mapping_time": 0.5,
                "steps": 15,
                "output_dir": str(tmp_path / "cfg_out"),
                "plot": True,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["run", "--config", str(cfg_path)]) == 0
    assert (tmp_path / "cfg_out" / "double_well_density_2d.png").exists()

    assert cli_main(["benchmark", "--grid", "20", "--subdivisions", "2", "--workers", "2"]) == 0
