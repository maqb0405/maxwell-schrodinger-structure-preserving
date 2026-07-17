# High-order structure-preserving method for the Maxwell-Schrodinger system

This repository contains the Python programs and representative numerical data
associated with the manuscript *High-order structure-preserving method for
Maxwell-Schrodinger system in electromagnetic field-particle interaction*.
The package reproduces the four numerical examples in Section 5, including the
temporal convergence curves, field plots, invariant histories, and Lagrange
multiplier histories.

## Package layout

```text
.
|-- Numerical_Tests/
|   |-- run_convergence_test_conservative.py
|   |-- run_example52.py
|   |-- run_example53.py
|   |-- run_example54.py
|   |-- plot_example*.py
|   |-- example51_outputs/ ... example54_outputs/
|   |-- ms_solver_conservative.py
|   `-- ms_solver_conservative_periodic_fixed.py
|-- Packages/
|   |-- exact_sol/
|   `-- gauss_quadrature/
|-- requirements.txt
|-- CITATION.cff
`-- LICENSE
```

The two files whose names begin with `ms_solver_` contain the common finite
element and time-discretization routines. The periodic variant is used only by
Example 5.3. The `Packages` directory contains the manufactured solution and
the Gauss quadrature/interpolation routines shared by the drivers.

## Recorded environment

The recorded calculations were performed under 64-bit Windows with the
following environment:

- Intel Core i7-12700H processor and 16 GB memory
- Python 3.7.9
- NGSolve/Netgen 6.2.2403
- NumPy 1.21.6
- Matplotlib 3.5.3
- SciPy 1.7.3

The Example 5.4 isosurface post-processing additionally requires
scikit-image. Version 0.19.3 is pinned in `requirements.txt` for compatibility
with Python 3.7.

Create an isolated environment and install the pinned dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS, activate the environment with
`source .venv/bin/activate`. If a Windows Python 3.7 installation stores
NGSolve under a different Python root, set `NGSOLVE_PYTHON_ROOT` before running
the programs. Newer Python installations do not require this compatibility
setting.

## Reproducing the numerical examples

Run all commands below from `Numerical_Tests`.

| Manuscript example | Numerical driver | Output directory | Figure program(s) |
| --- | --- | --- | --- |
| 5.1 | `run_convergence_test_conservative.py` | `example51_outputs` | `plot_example51_convergence.py` |
| 5.2 | `run_example52.py` | `example52_outputs` | `plot_example52.py` |
| 5.3 | `run_example53.py` | `example53_outputs` | `plot_example53_wavefunction.py`, `plot_example53_mass_energy.py`, `plot_example53_lambda.py` |
| 5.4 | `run_example54.py` | `example54_outputs` | `plot_example54_isosurface.py`, `plot_example54_mass_energy.py`, `plot_example54_lambda.py` |

For example:

```bash
cd Numerical_Tests
python run_convergence_test_conservative.py
python plot_example51_convergence.py
```

The field calculations for Examples 5.2-5.4 are started with:

```bash
python run_example52.py
python run_example53.py
python run_example54.py
```

Each driver writes into its own `example5*_outputs` directory. Existing files
with the same names are replaced. The supplied output directories contain the
representative histories and sampled fields used by the plotting programs, so
all post-processing can be checked without repeating the long three-dimensional
calculations:

```bash
python plot_example52.py
python plot_example53_wavefunction.py
python plot_example53_mass_energy.py
python plot_example53_lambda.py
python plot_example54_isosurface.py
python plot_example54_mass_energy.py
python plot_example54_lambda.py
```

## Recorded computational cost

The elapsed times below cover the complete time-integration loop, including
nonlinear assembly and solution, invariant evaluation, and scheduled field
sampling. Mesh construction and final figure generation are excluded.

| Example | Mesh elements | Time intervals | Elapsed time (s) | Time per interval (s) |
| --- | ---: | ---: | ---: | ---: |
| 5.2 | 1,346 | 40 | 4,502.66 | 112.57 |
| 5.3 | 24,433 | 35 | 25,910.08 | 740.29 |
| 5.4 | 53,613 | 15 | 22,462.71 | 1,497.51 |

These values describe the present single-process research programs. They are
not intended as optimized timing or scalability results. The three-dimensional
examples use repeated sparse direct factorizations and can require several
hours on the recorded hardware.

## Output data

- `convergence_errors.csv` stores the final errors for Example 5.1.
- `mass_energy_history.csv` stores time, mass, and total energy.
- `lambda_history.csv` stores the two Lagrange multipliers.
- The slice and snapshot CSV files store sampled three-dimensional fields for
  regenerating the Example 5.3 and 5.4 figures.
- Each evolution example includes a text summary of parameters, conservation
  defects, and recorded elapsed time.

## Citation and license

Citation metadata are provided in `CITATION.cff`. The source code and supplied
data are distributed under the MIT License; see `LICENSE`.
