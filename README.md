# Generalized Cell Mapping (GCM)

High-performance Python library for **Global Characteristic Analysis of Nonlinear Dynamical Systems** (ODEs, SDEs, and discrete maps) using Generalized Cell Mapping (Hsu, 1981).

本项目已从原始 MATLAB 代码库重构为现代 Python 科学计算包 `gcm`，并在命名规范、易用 API/CLI 与底层计算效率上完成了深度优化（原始 MATLAB 代码保留在 `CODE/` 目录作为参考）。

---

## Theory / 核心原理

Generalized Cell Mapping discretizes a bounded region of the continuous $d$-dimensional state space into $N$ regular cells plus one exterior absorbing **sink (trap) cell**. Each cell is sampled at $S$ sub-cell centers (and optionally $M$ Monte Carlo realizations for SDEs), integrated over one mapping horizon $\tau$, and mapped back to target cells to construct:

1. **Row-stochastic sparse transition matrix** $P \in \mathbb{R}^{(N+1)\times(N+1)}$ (`transition_matrix`) for **Markov / Quantitative Analysis** (probability evolution, stationary distributions, marginal PDFs, exact absorption probabilities).
2. **Directed transition graph** $A \in \{0,1\}^{(N+1)\times(N+1)}$ (`adjacency_matrix`) for **Topological / Qualitative Analysis** (attractors, saddles, basins of attraction, basin boundaries, escape basin, and stable/unstable manifolds).

---

## Key Architecture & Performance Highlights

- **Clean Domain-Driven Naming**: Self-documenting modules (`grid`, `dynamics`, `integrators`, `model`, `topology`, `markov`, `visualization`, `notifications`, `cli`) and attributes (`basins`, `exclusive_basins`, `escape_basin`, `boundary_cells`, `stable_manifold_cells`, `unstable_manifold_cells`).
- **Ergonomic `CellMapping` Facade**: One-line constructors (`from_preset`, `from_ode`, `from_sde`, `from_map`, `from_system`, `load`), scalar shape broadcasting (`grid_shape=100`, `subdivisions=3`), cached topology analysis, unified `.evolve()` / `.stationary_distribution()` / `.absorption_probabilities()` / `.plot_*()` methods, and JSON config-driven CLI.
- **High-Throughput Vectorized Computation**:
  - **Structure-of-Arrays (SoA) zero-allocation RK4 / SRK4 / Euler-Maruyama** integrators keep coordinate vectors 100% contiguous for CPU SIMD and L2 cache locality.
  - **Direct CSR block assembly** constructs compressed sparse transition matrices without COO→CSR histogramming or `vstack` overhead, with multi-threaded batching and optional GPU backends (`torch` / `cupy`).
  - **$O(V+E)$ topological analysis** via Cython iterative Tarjan SCC, $O(E)$ DAG condensation, and single multi-source BFS + SpMV manifold extraction (scales linearly even with thousands of saddles).
  - **Boundary-restricted absorption linear solver** solves $(I - Q_B) X_B = R_B$ solely on multi-domicile `boundary_cells`, yielding **14×+ speedups** with exact results.

---

## Installation

Requires Python 3.9+.

```bash
# Using uv (recommended)
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Or using pip
pip install -e ".[dev]"
```

Optional GPU acceleration backends:

```bash
pip install -e ".[torch]"   # CUDA or Apple Silicon MPS
# or
pip install -e ".[cupy]"    # CUDA via CuPy
```

---

## Quick Start

### 1. One-Line Analysis on Built-in Systems

```python
from gcm import CellMapping

# Build transition matrix & digraph (scalar grid_shape=80 broadcasts to (80, 80))
model = CellMapping.from_preset("double_well", grid_shape=80, subdivisions=3, n_workers=4)

# Global topological analysis (attractors, saddles, basins, boundaries, manifolds)
topology = model.analyze_topology()
print(topology.summary())

# Exact absorption probabilities & stationary Markov evolution
absorption = model.absorption_probabilities(topology)
evolution = model.stationary_distribution(max_steps=200, tol=1e-9)

# Visualizations
model.plot_topology(topology, save_path="outputs/topology.png")
model.plot_absorption_2d(absorption, group_index=0, save_path="outputs/absorption.png")
model.plot_density_2d(evolution, normalize_interior=True, save_path="outputs/density.png")
```

### 2. Custom ODE / SDE / Discrete Map

Any vectorized callable `f(time, state)` accepting `state` of shape `(N, d)` and returning `(N, d)` works directly:

```python
import numpy as np
from gcm import CellMapping

def damped_pendulum(time, state):
    theta, omega = state[:, 0], state[:, 1]
    return np.stack([omega, -0.2 * omega - np.sin(theta)], axis=-1)

model = CellMapping.from_ode(
    damped_pendulum,
    bounds=[(-np.pi, np.pi), (-3.0, 3.0)],
    grid_shape=80,
    subdivisions=3,
    mapping_time=1.0,
    time_step=0.05,
    n_workers=4,
)
print(model.analyze_topology().summary())
```

### 3. Command-Line Interface (`gcm`)

```bash
# List all built-in dynamical system presets
gcm list

# Run with scalar --grid / --subdivisions shorthands
gcm run double_well --grid 100 --subdivisions 3 --workers 4 --plot --save

# Run from a JSON experiment file
gcm run --config experiment.json

# Run full pipeline benchmark
gcm benchmark --grid 200 --subdivisions 3 --workers 4
```

### Built-in Presets (`SYSTEM_REGISTRY`)

- `duffing` — Forced Duffing oscillator (2D non-autonomous ODE, from `V1_tode.m`)
- `double_well` — Damped double-well Duffing oscillator (2D ODE)
- `fractional` — Fractional-stiffness nonlinear oscillator (2D ODE, from `V1_GPU_tode.m`)
- `fractional_sde` — Stochastic fractional nonlinear oscillator (2D SDE, from `V2_GPU_tode.m`)
- `van_der_pol` — Van der Pol limit-cycle oscillator (2D ODE)
- `lorenz` — 3D Lorenz chaotic system (from `V1_tode.m`)
- `henon` — 2D discrete Hénon map (from `V1_tode.m`)
- `bistable_1d` — 1D bistable pitchfork system $\dot{x} = x - x^3$

---

## Performance Benchmark

Measured on Apple Silicon (Python 3.11, NumPy 2.4, SciPy 1.17) on the 2D `double_well` ODE (`200 × 200` cells × `3 × 3` subdivisions = **360,000 trajectories**, 20 RK4 steps/trajectory = 7.2M RK4 stage evaluations):

| Stage | Initial Python v2.0 | Optimized v2.1 (SoA + Direct CSR + Boundary Solve) | Speedup |
| --- | ---: | ---: | ---: |
| Build transition matrix (1 worker) | `0.461s` | **`0.128s`** | **3.6×** |
| Build transition matrix (4 workers) | `0.140s` | **`0.051s`** | **2.8×** |
| Topological SCC + DAG + Manifolds | `0.023s` | **`0.021s`** ($O(V+E)$) | — |
| Markov evolution (100 steps) | `0.021s` | **`0.017s`** | **1.2×** |
| Exact absorption linear solve | `0.180s` | **`0.013s`** | **14.2×** |

---

## Project Layout

```
├── pyproject.toml              # Package metadata & `gcm` CLI entry point
├── src/gcm/
│   ├── grid.py                 # CellGrid discretization & SoA coordinate mapping
│   ├── dynamics.py             # DynamicalSystem & SoA-accelerated built-in systems
│   ├── integrators.py          # Zero-allocation SoA ODE/SDE/Map integrators (+ GPU)
│   ├── model.py                # MappingConfig, CellMapping facade, direct CSR builder
│   ├── topology.py             # Tarjan SCC, DAG condensation, basins, O(V+E) manifolds
│   ├── markov.py               # Markov evolution, marginals/PDFs, boundary absorption solve
│   ├── visualization.py        # 1D / 2D / 3D topology, density, and absorption plots
│   ├── notifications.py        # Env-configured SMTP completion emails
│   └── cli.py                  # `gcm` CLI tool
├── examples/                   # Runnable example scripts (ODE, SDE, discrete map)
├── tests/                      # Pytest unit & integration test suite
└── CODE/                       # Original legacy MATLAB implementation (preserved for reference)
```

---

## Running Tests

```bash
pytest
```

---

## License

MIT License. See [LICENSE](LICENSE).
