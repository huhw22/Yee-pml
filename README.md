# Yee-PML

[中文说明](README.zh-CN.md) · [Reference solver](yee_boundary/) · [Paper benchmarks](benchmarks/) · [Numerical data](data/)

Reference implementation and numerical experiments for *A discrete perfectly matched layer for the Yee scheme in systems with arbitrary charge*.

**Paper authors** Haowei Hu, Jiayi Sun, Yizhi Zhang, Wenxuan Wu, Zhilong Pan, Xiujie Deng, and Chuanxiang Tang (corresponding author).

The layer is designed to reproduce the boundary response of a Yee grid extended indefinitely into vacuum. It preserves the discrete admittance of each vacuum mode at the interface while changing its propagation factor to attenuate the field inside the layer. The construction accommodates arbitrary charge and current distributions within the physical domain.

The [solver](yee_boundary/layer.py) applies the layer on all six faces of a three-dimensional grid. It corrects directional differences in the curl and uses three memory variables per active cell, normal line and polarization. The physical domain uses the standard Yee update. The examples include initialization for a stationary charge and for a charge with a prescribed uniform prehistory.

## Reproduce the paper figures

From the repository root, use Python 3.12 in a virtual environment. The first check needs only the Python standard library. Plotting requires NumPy and Matplotlib.

```sh
python reproduce.py verify
python -m pip install numpy matplotlib
python reproduce.py figures
```

The first command regenerates all six CSV tables from the archived JSON records and compares them with [tables/](tables/). The last command writes nine PDF and PNG panels to `reproduced/figures/`. The manuscript combines the panels in LaTeX. The figure scripts use the archived records by default.

## Rerun the simulations

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python reproduce.py static
```

Choose any run below. The wave and moving-particle runs use a C++17 compiler with OpenMP support (`g++` on PATH, including MinGW-w64 on Windows). The timing benchmark uses Numba. Allow several GiB of free memory for the larger reference grids. The charged-particle runs evaluate quadratures for the initial fields and memory variables and can take considerably longer than the field updates.

| Panel | Command | Observable | Archived table |
| --- | --- | --- | --- |
| 3a | `python reproduce.py wave` | Near-wall error for a spherical pulse | [Wave](tables/5.1-wave.csv) |
| 3b | `python reproduce.py static` | Departure from electrostatic equilibrium over 80 steps | [Static](tables/5.2-static.csv) |
| 3c | `python reproduce.py bunch` | Four particles entering a magnetic field | [Error](tables/5.3-bunch.csv), [trajectories](tables/5.3-trajectories.csv) |
| 4a | `python reproduce.py layers` | Single-particle peak error for six layer thicknesses | [Layers](tables/5.4-layers.csv) |
| 4b | `python reproduce.py timing` | Storage, arithmetic counts and median field-update time | [Cost](tables/5.4-cost.csv) |

A run writes `reproduced/<name>.json`. Use `python reproduce.py figures --use-runs` to plot local results, with archived data for any missing runs. Each input path is printed. Use `python reproduce.py tables --use-runs` to export just the CSV files. All generated files stay under `reproduced/`.

For panels 3a–c the archived peak relative errors for the matched layer are approximately `4.11e-6`, `1.57e-15` and `8.84e-5`. The corresponding CFS-CPML values are `3.97e-4`, `1.19e-1` and `1.79e-1`. Panel 3a uses the default CFS-CPML profile. The wave table also contains a second profile for comparison.

Floating-point roundoff, especially in the static test, varies with the numerical libraries. Timing depends on the machine and workload. Panel 4b times a complete field update over the physical box and all six layers. The two methods use the same Yee loop with compiled boundary kernels. Initialization, JIT compilation, particle deposition and warm-up are excluded. The [timing record](data/timing.json) includes the processor, software versions and individual measurements. On Linux, `--cpu N` selects a logical CPU for the timing run.

## Use the reference implementation

The compact [Python package](yee_boundary/) is intended for integration and standalone examples. The [benchmark programs](benchmarks/) retain the numerical paths used to produce the paper data, including the CFS-CPML comparison and the larger reference grids. Use [reproduce.py](reproduce.py) for the paper figures.

The default layer contains 12 cells per face, including one vacuum cell next to the physical domain. The implementation assumes a uniform Cartesian grid with $h=c=\epsilon_0=\mu_0=1$ and $0<\Delta t<1/\sqrt{3}$. Particle trajectories and the support of all deposition and interpolation stencils must stay inside the physical domain.

```sh
python examples/one_line.py
python -m examples.your_solver
python -m examples.verify static
```

The first example shows the recurrence on one grid line. The second uses caller-owned field arrays. The third checks the stationary-charge example against its stored reference. The default backend uses NumPy. Select `backend="numba"` for compiled single-threaded kernels.

## Example

The physical domain contains $20\times16\times16$ cells with six additional cells per face. The initial fields vanish. A closed current loop with zero discrete divergence drives the system for the first 12 steps.

```python
import numpy as np
from yee_boundary import MatchedYee

box = MatchedYee((20, 16, 16), layers=6, dt=0.5)
loop = np.zeros_like(box.E)
loop[0, 10, 8, 8], loop[0, 10, 9, 8] = 1, -1
loop[1, 11, 8, 8], loop[1, 10, 8, 8] = 1, -1

for n in range(120):
    current = np.sin(np.pi * (n + 0.5) / 12) ** 4 * loop if n < 12 else None
    box.step(current)
    if n + 1 in (12, 36, 72, 120):
        print(n + 1, np.linalg.norm(box.E))
```

Given $J^{n+1/2}$, `box.step(current)` advances $(E^n,B^{n-1/2})$ to $(E^{n+1},B^{n+1/2})$. The arrays `current`, `box.E` and `box.B` have shape `(3, nx, ny, nz)`. The electric field norm in the physical domain is approximately 0.3990 at step 12 and 0.02410 at step 120.

For an external time loop, [`advance`](examples/your_solver.py) applies `correct_e_difference` to each forward electric difference before updating B, then `correct_b_difference` to each backward difference of the updated B. Each call advances its associated memory. The outer tangential electric field is set to zero by `restore_pec` after the electric update.

## Layer thickness and near-wall field error

The [thickness study](examples/thickness.py) uses a [smooth pulse](examples/pulse.py) and a common vacuum reference. The observation region comprises the outer two cells of the physical domain along each face. The ordinate is the norm of the error in the six field components over this region, normalized by the maximum reference norm over the observation window. Shading marks the source duration.

![Relative near-wall field error for layers of 4, 8 and 12 cells](docs/thickness.png)

Over 200 steps, the peak relative errors for 4, 8 and 12 cells per face are $9.95\times10^{-3}$, $1.04\times10^{-4}$ and $4.11\times10^{-6}$, respectively. The command `python -m examples.thickness` computes these values. Use Matplotlib with `python -m examples.thickness --plot outputs/thickness.png`.

The [benchmark definitions](docs/reproduction.md) cover static charge, the pulse, charge displacement and two single-particle configurations. The latter share a straight prehistory at $0.30c$ along $+x$ with $\Delta t=0.5$. With SciPy installed, `python -m examples.verify all` runs all five cases.
