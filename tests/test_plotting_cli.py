"""Smoke tests for Matplotlib 1D/2D/3D plotting and the CLI."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gcm.cli import main as cli_main
from gcm.config import GCMConfig
from gcm.mapping import build_gcm
from gcm.plotting import plot_marginal_2d, plot_marginals_1d, plot_qualitative
from gcm.qualitative import analyze_qualitative
from gcm.quantitative import evolve_distribution
from gcm.systems import bistable_1d, double_well_duffing, lorenz_system


def test_plotting_1d_2d_3d(tmp_path: Path) -> None:
    # 1D
    res1 = build_gcm(
        GCMConfig((21,), (2,), [(-2.0, 2.0)], step_size=0.05, mapping_time=0.3),
        bistable_1d(),
    )
    qual1 = analyze_qualitative(res1.adjacency_matrix, res1.sink_cell)
    quant1 = evolve_distribution(res1.transition_matrix, steps=20)
    f1 = plot_qualitative(qual1, res1.cell_space, save_path=tmp_path / "q1.png")
    f1m = plot_marginals_1d(quant1.distribution, res1.cell_space, save_path=tmp_path / "m1.png")
    plt.close(f1)
    plt.close(f1m)
    assert (tmp_path / "q1.png").stat().st_size > 0
    assert (tmp_path / "m1.png").stat().st_size > 0

    # 2D
    res2 = build_gcm(
        GCMConfig((15, 15), (2, 2), [(-2.0, 2.0), (-2.0, 2.0)], step_size=0.05, mapping_time=0.5),
        double_well_duffing(),
    )
    qual2 = analyze_qualitative(res2.adjacency_matrix, res2.sink_cell)
    quant2 = evolve_distribution(res2.transition_matrix, steps=20)
    f2 = plot_qualitative(qual2, res2.cell_space, save_path=tmp_path / "q2.png")
    f2m = plot_marginal_2d(quant2.distribution, res2.cell_space, save_path=tmp_path / "m2.png")
    plt.close(f2)
    plt.close(f2m)
    assert (tmp_path / "q2.png").stat().st_size > 0
    assert (tmp_path / "m2.png").stat().st_size > 0

    # 3D
    res3 = build_gcm(
        GCMConfig(
            (6, 6, 6),
            (2, 2, 2),
            [(-15.0, 15.0), (-20.0, 20.0), (0.0, 35.0)],
            step_size=0.02,
            mapping_time=0.1,
        ),
        lorenz_system(),
    )
    qual3 = analyze_qualitative(res3.adjacency_matrix, res3.sink_cell)
    f3 = plot_qualitative(qual3, res3.cell_space, save_path=tmp_path / "q3.png")
    plt.close(f3)
    assert (tmp_path / "q3.png").stat().st_size > 0


def test_cli_list_run_benchmark(tmp_path: Path) -> None:
    assert cli_main(["list"]) == 0
    assert (
        cli_main(
            [
                "run",
                "bistable_1d",
                "--cells",
                "21",
                "--subcells",
                "2",
                "--steps",
                "20",
                "--output-dir",
                str(tmp_path),
                "--save-matrix",
                "--plot",
            ]
        )
        == 0
    )
    assert (tmp_path / "bistable_1d_gcm.npz").exists()
    assert (tmp_path / "bistable_1d_qualitative.png").exists()
    assert (tmp_path / "bistable_1d_marginals_1d.png").exists()
    assert cli_main(["benchmark", "--cells", "20", "20", "--subcells", "2", "2"]) == 0
