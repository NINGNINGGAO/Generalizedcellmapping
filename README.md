# Generalized Cell Mapping (GCM)

High-performance Python library for **Global Characteristic Analysis of Nonlinear Dynamical Systems** (ODEs, SDEs, and discrete maps) using Generalized Cell Mapping (Hsu, 1981).

本项目已从原始 MATLAB 代码库重构并全面优化为现代 Python 科学计算包 `gcm`（保留 `CODE/` 目录作为原始 MATLAB 参考实现）。

---

## Theory / 核心原理

Generalized Cell Mapping discretizes a bounded region of the continuous $d$-dimensional state space into $N$ regular cells plus one exterior absorbing **sink (trap) cell**. Each cell is sampled at $S$ sub-cell centers (and optionally $M$ Monte Carlo realizations for SDEs), integrated over one mapping time step $\tau$, and mapped back to target cells to construct:

1. **Row-stochastic sparse transition matrix** $P \in \mathbb{R}^{(N+1)\times(N+1)}$ (`transition_matrix`) for **Quantitative Analysis** (Markov probability evolution, stationary distributions, marginal PDFs, exact absorption probabilities).
2. **Directed transition graph** $A \in \{0,1\}^{(N+1)\times(N+1)}$ (`adjacency_matrix`) for **Qualitative Topological Analysis** (attractors / persistent groups, saddles / unstable invariant sets, domains of attraction, basin boundaries, and stable/unstable manifolds).

---

## Key Refactoring & Optimization Highlights

| Area | Legacy MATLAB (`CODE/`) | Refactored Python (`src/gcm/`) |
| --- | --- | --- |
| **Grid & Sampling** (`Z_K`, `K_Z`, `G`, `smG`, `F`) | Recomputed `repmat`/`repelem` every batch | Vectorized `CellSpace` with precomputed sub-cell offsets & C-order strides |
| **Transition Matrix** (`V1_MAT`, `V2_MAT`, `gnn`) | Dynamic `eval`, `unique(..., 'rows')`, `histc` | Memory-chunked per-batch CSR blocks (`scipy.sparse.vstack`), optional multithreading & GPU (`torch` / `cupy`) |
| **Integrators** (`V1_mapping`, `V2_mappingtest`) | Off-by-one step loop (`0:h:OSS`), no RNG seed | Exact step schedule landing at `t0 + mapping_time`, ODE (`rk4`, `heun`, `euler`), SDE (`srk4`, `euler_maruyama`), discrete `map`, reproducible `SeedSequence` |
| **SCC & Condensation** (`Gabow`, `Gabowwolf`, `CMP`) | Recursive Gabow hitting `RecursionLimit = 1000`, sparse matrix mutation in loop | Iterative Cython Tarjan SCC (`scipy.sparse.csgraph`) + $O(E)$ DAG condensation |
| **Basins & Manifolds** (`GSLY`, `matly`, `FCMP`) | Unvisited repeated traversals; `NEWplot.m` used un-expanded condensed indices for `D` | Cython BFS on condensed DAG & transpose; exact uncompressed per-attractor basins `domains` & `exclusive_domains` |
| **Quantitative Analysis** (`MATANA`, `GRA`) | Negative iteration flag; multi-dim loop bug in `GRA.m` | Pre-transposed CSR SpMV, convergence tolerance, 1D/2D marginals & PDFs, sparse linear solve for exact absorption probabilities |
| **Visualization & Security** (`NEWplot`, `mailTome`, `main.m`) | Scatter-only 2D plots; hardcoded SMTP credentials | Fast 1D/2D/3D Matplotlib plots (grid-rendered basins + manifolds + 2D heatmaps); env-var SMTP credentials |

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

### Python API

```python
import numpy as np
from gcm import (
    GCMConfig,
    absorption_probabilities,
    analyze_qualitative,
    build_gcm,
    double_well_duffing,
    evolve_distribution,
    plot_marginal_2d,
    plot_qualitative,
)

# 1. Configure state space & integrator
config = GCMConfig(
    large_cell_size=(80, 80),
    small_cell_size=(3, 3),
    state_space=[(-2.0, 2.0), (-2.0, 2.0)],
    mode="ode",
    step_size=0.05,
    mapping_time=1.0,
    n_workers=4,
)

# 2. Build sparse transition matrix P and digraph A
result = build_gcm(config, rhs=double_well_duffing(damping=0.25))

# 3. Qualitative global analysis (attractors, saddles, basins, boundaries, manifolds)
qual = analyze_qualitative(result.adjacency_matrix, sink_cell=result.sink_cell)
print(qual.summary())

# 4. Quantitative analysis (Markov evolution & exact absorption probabilities)
quant = evolve_distribution(result.transition_matrix, steps=100, tol=1e-9)
abs_probs = absorption_probabilities(result.transition_matrix, qual)

# 5. Visualize
plot_qualitative(qual, result.cell_space, save_path="outputs/qualitative.png")
plot_marginal_2d(quant.distribution, result.cell_space, save_path="outputs/marginal_2d.png")
```

### Custom Dynamical System

Any vectorized callable `rhs(t, y)` taking `y` of shape `(N, d)` and returning shape `(N, d)` works directly:

```python
def custom_oscillator(t, y):
    x1, x2 = y[:, 0], y[:, 1]
    return np.stack([x2, -0.2 * x2 - np.sin(x1)], axis=-1)
```

### Command-Line Interface (`gcm`)

```bash
# List all built-in dynamical system presets
gcm list

# Run qualitative & quantitative analysis with plots and saved sparse matrix
gcm run double_well --cells 80 80 --subcells 3 3 --workers 4 --plot --save-matrix

# Run stochastic SDE analysis
gcm run fractional_sde --noise 0.1 --mc 4 --seed 42 --plot

# Run performance benchmark
gcm benchmark --cells 200 200 --subcells 3 3 --workers 4
```

### Built-in Systems

- `duffing`: Forced Duffing oscillator (2D ODE, from `V1_tode.m`)
- `double_well`: Damped double-well Duffing oscillator (2D ODE)
- `fractional`: Nonlinear oscillator with quadratic damping & fractional stiffness (2D ODE, from `V1_GPU_tode.m`)
- `fractional_sde`: Stochastic fractional nonlinear oscillator (2D SDE, from `V2_GPU_tode.m`)
- `van_der_pol`: Van der Pol limit-cycle oscillator (2D ODE)
- `lorenz`: 3D Lorenz system (from `V1_tode.m`)
- `henon`: 2D discrete Hénon map (from `V1_tode.m`)
- `bistable_1d`: 1D bistable pitchfork system $\dot{x} = x - x^3$

---

## Performance Benchmark

Measured on Apple Silicon (Python 3.11, NumPy 2.4, SciPy 1.17) on the 2D `double_well` ODE (`step_size=0.05`, `mapping_time=1.0`, 20 RK4 steps/trajectory):

| Grid | Sub-cells | Total Trajectories | Workers | Build Time | Qualitative SCC + DAG + BFS |
| --- | --- | ---: | ---: | ---: | ---: |
| `100 × 100` | `3 × 3` | 90,000 | 1 | `0.113s` | `0.006s` |
| `100 × 100` | `3 × 3` | 90,000 | 4 | `0.066s` | `0.006s` |
| `200 × 200` | `3 × 3` | 360,000 | 4 | `0.162s` | `0.023s` |

---

## Project Layout

```
├── pyproject.toml          # Package metadata & CLI entry point
├── src/gcm/
│   ├── config.py           # GCMConfig & strict parameter validation
│   ├── grid.py             # CellSpace state-space discretization
│   ├── integrators.py      # Vectorized ODE/SDE/map integrators (NumPy / PyTorch / CuPy)
│   ├── systems.py          # Built-in dynamical systems & presets
│   ├── mapping.py          # Memory-chunked sparse transition matrix builder & save/load
│   ├── qualitative.py      # Tarjan SCC, DAG condensation, basins, boundaries, manifolds
│   ├── quantitative.py     # Markov evolution, marginals/PDFs, absorption probabilities
│   ├── plotting.py         # 1D / 2D / 3D Matplotlib visualizations
│   ├── notify.py           # Environment-variable-based SMTP notifications
│   └── cli.py              # `gcm` CLI tool
├── examples/               # Runnable example scripts (ODE, SDE, discrete map)
├── tests/                  # Pytest unit & integration test suite
└── CODE/                   # Original legacy MATLAB implementation (preserved for reference)
```

---

## Running Tests

```bash
pytest
```

---

## License

MIT License. See [LICENSE](LICENSE).
