# Maxwell-Schrodinger numerical examples | v1.3.2

Examples 5.1-5.4 and Appendix A of the revised manuscript. Run from this directory.

## Reproduce the results from saved data

```sh
python -m pip install -r requirements-plot.txt
python plot.py all
python verify.py
```

No NGSolve or time stepping is needed. The commands regenerate the included
`results/` from `data/` and check the data, Newton histories and printed values.

- `figures/`: 25 PNGs for Figures 1-14. Use `python plot.py 53` for Example 5.3 only.
- `tables/`: Tables 1, 2, 3 and A.1 as CSV. Use `python tables.py` to skip plotting.
- `diagnostics.json`: iteration ranges, reference refinement, within-step deviations,
  phase at the origin and cost ratios. The phase slope is a linear fit to the
  unwrapped phase at integer times from 0 to 7.

For the original PNG bytes, the main environment used Python 3.10, NumPy 2.2.6,
SciPy 1.15.3, Matplotlib 3.10.8 and scikit-image 0.25.2 on Windows, with Times New Roman.
Figures 2, 3 and 8-10 used a second Python with Matplotlib 3.5.3 and NumPy 1.21.6.
Use `python plot.py all --legacy-python PATH_TO_SECOND_PYTHON` and then
`python verify.py --exact-figures` for that optional check. Other environments
can change fonts, margins and PNG metadata.

## Recompute the solutions

Install `python -m pip install -r requirements.txt`. Use a short ASCII path on
Windows for Netgen. New computations write to `runs/` and never replace `data/`.

| Command | Parameters | Manuscript |
|---|---|---|
| `python run.py 51` | Ns=8, k=2,3, T=1, N=100,150,200,300; k=4 references | Fig. 1; Tables 1-2 |
| `python run.py 52-fields` | Ns=24, k=2, dt=0.025, T=1, s=1 | Figs. 2-4; Table 3, row 1 |
| `python run.py 52-newton` | Same mesh, dt=0.1, T=1; replace A0 by s A0, s=1,2 | Table 3, rows 2-3 |
| `python run.py 52-interval` | Ns=24, k=2, dt=0.025, T=0.5; 20 time polynomials | Fig. 5 |
| `python run.py 52-long` | Ns=8, k=2, dt=0.1, T=100, both modes | Fig. 6; Table A.1 |
| `python run.py 53 --mode both` | Periodic, 24,433 tetrahedra, k=1, dt=0.2, T=7 | Figs. 7-11; Table A.1 |
| `python run.py 54 --mode both` | Homogeneous boundary data, 53,613 tetrahedra, k=1, dt=0.1, T=1.5 | Figs. 12-14; Table A.1 |

After all seven commands, `python plot.py all --from-runs` writes the new results
to `runs/results/`. Figure 7 uses the supplied geometry of the same mesh.
For 3D, use `--mode on` or `--mode off` separately if needed. For example, to
continue from five steps to 35 in total:

```sh
python run.py 53 --mode on --steps 5
python run.py 53 --mode on --resume --steps 35
```

All examples use spatial degree 1. Each constrained step starts from the previous
accepted fields, predicts without multipliers, then uses the predicted fields
and zero multipliers to start the constrained Newton iteration. Only the corrected
solution advances in time. New runs allow up to 60 Newton iterations per phase.
Both Newton tolerances are 1e-10 (1e-12 for `52-long`).
Totals include prediction. The "Without" rows are independent runs.
Table A.1 uses method time for 5.2 and step time including diagnostics and sampling
for 5.3-5.4. Both modes retain the same sampling schedule for timing. Only the
snapshots used in the paper are distributed. Times and round-off errors can vary.

Archived configurations record the original production files. `manifest.json`
checks this distribution, including the streamlined run and plot scripts.

For Eq. (5.2), compare final fields in the spatial L2 norm to k=4, dt=1/800;
rates compare adjacent rows. The 1/1600 reference checks sensitivity only.
In 5.1, `steps.csv` lists `predictor_iterations`, `iterations` (correction)
and `total_iterations` for each step.
`python run.py 51-reference` recomputes the two references from archived FE matrices
using field elimination and the two scalar constraint equations.

Recorded production environments: 2D Newton runs, Python 3.7.9 / NGSolve 6.2.2403
(i7-12700H, 16 GB); 3D, Python 3.10.20 / NGSolve 6.2.2602-2-g9a0a30704
(i9-13900KF, 64 GB). For the large 3D runs use a machine with comparable memory.
