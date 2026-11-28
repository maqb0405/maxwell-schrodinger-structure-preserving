# Maxwell-Schrodinger numerical examples

Version 1.2.0: programs and saved data for Examples 5.1-5.4 of the revised manuscript.
Examples 5.1 and constrained 5.2 retain unconstrained prediction; 5.3 and 5.4 do not use prediction.
Both Newton residual and correction tolerances are `1e-10`.

## Setup

Use Python with Netgen/NGSolve. From this folder:

```sh
python -m pip install -r requirements.txt
python verify.py
```

Recorded environments: 5.1/5.2 used Python 3.7.9, NGSolve 6.2.2403 and NumPy 1.21.6;
5.3/5.4 used Python 3.10.20, NGSolve 6.2.2602-2-g9a0a30704 and NumPy 2.2.6.
Use these versions for close numerical reproduction; other versions can change round-off and iteration counts.
The 2D runs used an i7-12700H/16 GB computer; the 3D runs used an i9-13900KF/64 GB computer.

## Run

| Example | Parameters | Command |
|---|---|---|
| 5.1 | Ns=8, 138 triangles, p=1, k=2/3, T=1; tau=1/N, N=100,150,200,300,400,600,800 | `python run.py 51` |
| 5.2 fields | Ns=24, 1346 triangles, p=1, k=2, tau=0.025, T=1; multipliers on | `python run.py 52-fields` |
| 5.2 interval curves | Same fine mesh and degrees; tau=0.025, T=0.5; multipliers on | `python run.py 52-interval` |
| 5.2 long-time comparison | Ns=8, 138 triangles, p=1, k=2, tau=0.1, T=100; both modes | `python run.py 52-long` |
| 5.3 | Saved periodic mesh, 24433 tetrahedra, p=k=1, tau=0.2, T=7 | `python run.py 53 --mode both` |
| 5.4 | Saved boundary-constrained mesh, 53613 tetrahedra, p=k=1, tau=0.1, T=1.5 | `python run.py 54 --mode both` |

New results go to `runs/`; existing results are not overwritten. Use `--output` for another directory,
`--k 2` or `--k 3` for one 5.1 degree, and `--mode on` or `--mode off` for one 3D case.
`--smoke-test` performs a short check, not a manuscript calculation.
The optional initial Gauss-constraint check is `python run.py 51-gauss`.

```sh
python run.py 53 --mode on --steps 5 --output runs/53_on
python run.py 53 --mode on --resume --steps 35 --output runs/53_on
python run.py 51 --analyze-only --output runs/51_check
```

`--steps` is the total target, including completed steps. Resume is supported for 5.3/5.4.
The 5.1 tables use `err(tau)=||w_tau(T)-w_(tau/2)(T)||_L2` and
`rate(tau)=log2(err(tau)/err(tau/2))`, with rows at 1/100, 1/150 and 1/200.

## Figures and Data

```sh
python plot.py all
```

This reads `data/` and writes `figures/`, without NGSolve or time integration.
Use `51`, `52`, `53` or `54` instead of `all` for one example; only NumPy, SciPy,
Matplotlib and scikit-image are needed for plotting. The manuscript figure styles are retained.

`data/` includes CSV histories, parameters, meshes, final fields/checkpoints, the 5.2 time polynomials,
and the 3D mesh geometry. `data/tables/` contains the convergence and multiplier-comparison tables.
The 5.2 comparison counts and times include prediction; the 3D step times include diagnostics and
field sampling. Compare times only within a pair on the same computer.
`manifest.json` checks file integrity; `copy_provenance.json` identifies copied source data.
Historical paths inside saved metadata are not required to run this package.
