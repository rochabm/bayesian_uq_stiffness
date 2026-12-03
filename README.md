# Bayesian inversion and uncertainty quantification of myocardial stiffness

Code to reproduce the results of the paper

> *Bayesian framework for patient-specific cardiac ... (2026)*

The stiffness is inferred as the log-stiffness m = ln C, with a Gaussian prior of BiLaplacian type, a MAP estimate by inexact Newton-CG, and a Laplace approximation of the posterior.

The same code runs on the idealized ellipsoid LV (Cases 1–2) and on any
patient LV mesh given as a `.vtu` with fibrosis labels (Case 3).

## Quick start

```bash
conda env create -f environment.yml && conda activate fenicsx-env-08
# MAP of Case 2 (ellipsoid, stiff inclusion) by inexact Newton-CG, a few minutes
# (tolerances of the paper runs: 12 iterations, C_rel_L2 = 1.44 %, Table 3):
python -m drivers.map --mesh ellipsoid --cases fibrosis --methods newtoncg \
    --gtol 1e-6 --ftol 1e-12
# ... and its Laplace approximation (100 eigenpairs):
python -m drivers.uq --mesh ellipsoid --case fibrosis --data-noise 0 \
    --map-from results/map/fibrosis/m_map_newtoncg_fibrosis.npy
```

Run every command from the repository root: the scripts are called as modules
(`python -m <folder>.<script>`), and the ellipsoid mesh is created once in
`lv_ellipsoid/` there. Outputs go to `results/`.

## Paper results

| Result | Command | Time (serial) | Section |
|---|---|---|---|
| Table 2, Fig. 1 — prior calibration | `python -m priors.prior_calibration ...` (three cases) | minutes | [Step 1](#step-1--prior-calibration-table-2-fig-1) |
| Fig. 2 — Taylor test | `python -m verification.taylor_test_log` | ~1 min | [Step 2](#step-2--gradient-and-hessian-verification-fig-2) |
| Table 3 — MAP, noise study | `bash ellipsoid/run_noise_study.sh --gtol 1e-6 --ftol 1e-12 --maxiter 1000` | ~1 h | [Step 3](#step-3--map-estimation-cases-12-l-bfgs-b-vs-inexact-newton-cg-table-3-fig-3) |
| Figs. 3–8, Table 4 — UQ, sparse data | `bash ellipsoid/run_uq_study.sh all` | ~3 h | [Step 4](#step-4--uncertainty-quantification-and-sparse-measurements-cases-12-sections-3233-figs-48-table-4) |
| Figs. 9–11, Table 5 — patient LV | `bash patient/run_patient.sh run` then `... figures` | ~1.5 h | [Step 5](#step-5--case-3-patient-specific-lv-section-34-figs-911-table-5) |

The results were computed with dolfinx 0.8 (see [Requirements](#requirements)).
`paper-v1` is the code as submitted; `paper-v2` is the same results with the
shared `cardiac_uq` package and one driver for both geometries.

---

## Requirements

```bash
conda env create -f environment.yml      # dolfinx 0.8 and everything below
conda activate fenicsx-env-08
```

| Package | Version of the paper runs | Needed for |
|---|---|---|
| dolfinx (fenics-dolfinx) | **0.8.0** (PETSc 3.21.6 with MUMPS, MPICH 4.3.2, Python 3.11) | forward and inverse problems |
| [cardiac-geometriesx](https://github.com/ComputationalPhysiology/cardiac-geometriesx) | 0.5.5 (with cardiac-geometries-core 1.5.0, gmsh) | ellipsoid mesh of Cases 1–2 |
| numpy, scipy, matplotlib, meshio, h5py | | everything |
| pyvista | | rendered 3-D heart figures |
| [SciencePlots](https://github.com/garrettj403/SciencePlots) (optional) | | paper style; without it the same look is set from plain rcParams |

**Use dolfinx 0.8.** With dolfinx 0.10 the forward solver stops with
`TypeError: NonlinearProblem.__init__() takes 3 positional arguments but 4 were given`
(API change), and the node ordering, hence the selected measurement points, differs.

---

## Data

| File | Content |
|---|---|
| `data/lv_patient_7_tissue.vtu` | patient LV of Case 3 (Patient 7): 13754 nodes, 63932 tetrahedra, cell field `tissue` (0 healthy, 1 and 2 fibrosis); the fibres are computed rule-based (+40° endo, −50° epi) when the mesh is read |
| `data/lv_ellipsoid.vtu` | ellipsoid LV of Cases 1–2: 771 nodes, 2838 tetrahedra, `tissue` = 0, fibres of cardiac-geometriesx as `f_0`, `s_0`, `n_0`; optional (see below) — the paper runs build the mesh with `--mesh ellipsoid` |

Any LV mesh in the same format (tetrahedra and a cell field `tissue`, flat base)
can be used with `--mesh <file>.vtu`.

---

## Drivers and configs

The inverse problems are run by two drivers. Both work on the ellipsoid
(`--mesh ellipsoid`) and on any LV mesh given as a `.vtu` with the cell field
`tissue` (labels 1, 2 = fibrosis), e.g. `--mesh data/lv_patient_7_tissue.vtu`.

- **`drivers/map.py` — MAP estimate.** Generates the synthetic data for a true
  stiffness field (optionally with noise), then minimizes the negative log-posterior
  in m = ln C with L-BFGS-B and/or inexact Newton-CG (`--methods`), from the same
  initial guess. Writes the MAP points (`m_map_<method>_<case>.npy`), the error
  metrics and costs (`metrics_<case>.json`), the fields for ParaView and the
  convergence histories.
- **`drivers/uq.py` — Laplace approximation.** Computes the MAP point (or loads it
  with `--map-from`), the leading eigenpairs of the prior-preconditioned
  data-misfit Hessian, the pointwise posterior variance and posterior samples. On
  `.vtu` meshes it also writes the regional statistics and the regional stiffness
  QoIs (fibrosis / border / healthy tissue).

Defaults come from `configs/<driver>_ellipsoid.json` or `configs/<driver>_patient.json`,
chosen by `--mesh`. Options on the command line win; `--config FILE` uses another
file. On the ellipsoid, `drivers/uq.py` takes the calibrated prior of the case when
`--gamma`/`--delta` are not given.

The true field is chosen with `--cases` (`drivers/map.py`, several allowed) or
`--case` (`drivers/uq.py`):

- `linear` — 2 kPa to 3 kPa along x (Case 1); any mesh.
- `inclusion` (or `fibrosis`) — a smooth stiff sphere, 6 kPa in 2 kPa (Case 2); its
  centre is given in ellipsoid coordinates, so it is meant for the ellipsoid.
- `tissue` — 2 kPa in healthy tissue and 6 kPa in the labelled fibrosis (Case 3);
  `.vtu` meshes only. `--truth-space P1` (default, nodal average) or `DG0`
  (cell-wise); `--c-healthy` and `--fibrosis-factor` change the values.

The ellipsoid is also available as a `.vtu` in the same format as the patient mesh,
`data/lv_ellipsoid.vtu` (made by `python -m tools.make_lv_ellipsoid_vtu` from
cardiac-geometriesx, with its fibres stored as `f_0`, `s_0`, `n_0`). It gives the same
results as `--mesh ellipsoid` (Case 2 at 0 % noise: same iterations and errors) and
needs no mesh generation; the paper results are computed with `--mesh ellipsoid`.

```bash
python -m drivers.map --mesh data/lv_ellipsoid.vtu --fiber-vtu data/lv_ellipsoid.vtu \
    --config configs/map_ellipsoid.json --cases fibrosis --methods newtoncg
```

Another patient, with the prior of Case 3 (calibrate a new prior first, Step 1, if
the geometry or the fibrosis differ much from Patient 7):

```bash
python -m drivers.map --mesh data/Patient_X.vtu --num-nodes 128 --load -3 \
    --order 4 --gamma 2.038 --delta 0.1234 --output-dir results/patients/X/map
python -m drivers.uq  --mesh data/Patient_X.vtu --num-nodes 128 --load -3 \
    --order 4 --gamma 2.038 --delta 0.1234 --k-eig 1100 \
    --map-from results/patients/X/map/tissue/m_map_newtoncg_tissue.npy \
    --output-dir results/patients/X/uq
```

---

## Step 1 — Prior calibration (Table 2, Fig. 1)

`priors/prior_calibration.py` computes the calibrated (gamma, delta) of the prior
for each case; `priors/plot_prior_calibration.py` draws the figures.

```bash
# Case 1 (ellipsoid, linear truth)                                     (~1 min)
# The paper uses gamma = 6.22, delta = 9.85e-3, set by hand for these targets;
# this command gives the calibrated pair gamma = 6.61, delta = 1.058e-2.
python -m priors.prior_calibration --mesh ellipsoid --order 2 --log --m0 0.693147 \
    --truth linear --sigma 0.2027326 --rho 50 --output-dir results/priors/calib_case1

# Case 2 (ellipsoid, spherical fibrosis)                               (~1 min)
python -m priors.prior_calibration --mesh ellipsoid --order 2 --log --m0 0.693147 \
    --truth fibrosis --match-truth --output-dir results/priors/calib_case2

# Fig. 1: prior of Case 2
python -m priors.plot_prior_calibration results/priors/calib_case2 \
    --plane-point -5 -2 -9 --plane-normal 0 1 0

# Case 3 (patient LV, segmented fibrosis), k = 4                       (~10 min)
python -m priors.prior_calibration --mesh data/lv_patient_7_tissue.vtu --order 4 --log \
    --m0 0.6931471805599453 --truth tissue --match-truth --centre-truth \
    --output-dir results/priors/calib_case3

# Optional: the same figures for Case 3 (not in the paper)
python -m priors.plot_prior_calibration results/priors/calib_case3
```

Each calibration writes to its `--output-dir`:

| File | Content |
|---|---|
| `calib_summary.txt` | targets, achieved std and correlation length, **`gamma_calibrated`, `delta_calibrated`** (Table 2) |
| `calib_corr.txt` | measured correlation vs distance, and the Matérn curve |
| `calib_fields.npz` | mesh, prior std, prior samples, truth (input of the plot script) |
| `calib_fields.xdmf/.h5`, `calib_fields.vtu` | the same fields for ParaView |

The plot script writes into the same folder:

| File | Content |
|---|---|
| **`fig_prior_3d.pdf/.png`** | **Fig. 1** of the paper (from `calib_case2`) |
| `fig_prior_calibration.pdf/.png` | measured correlation vs the Matérn curve, histogram of the prior std |
| `fig_prior_samples.pdf/.png` | the same fields on a planar cut |

---

## Step 2 — Gradient and Hessian verification (Fig. 2)

Taylor remainder test of the adjoint gradient and the Hessian action of the MAP
functional in m = ln C (Case 1 setup, the same code as the MAP and UQ runs):

```bash
python -m verification.taylor_test_log      # ~1 min
```

It prints the remainders, the rates between consecutive eps and the average
rates (2.00 and 3.00). Outputs in `results/verification/` (change with `--output-dir`):

| File | Content |
|---|---|
| **`fig_taylor_log.pdf/.png`** | **Fig. 2** of the paper |
| `taylor_remainders_log.txt` | eps, R_grad, R_hess |

---

## Step 3 — MAP estimation, Cases 1–2: L-BFGS-B vs inexact Newton-CG (Table 3, Fig. 3)

`drivers/map.py --mesh ellipsoid` computes the MAP point of m = ln C with both
optimizers, from the same initial guess (C ~ U(2, 10) kPa, seed 57), with the
same bounds (C in [1, 16] kPa) and the same stopping criteria. The synthetic
data are generated by `cardiac_uq/synthetic.py` (64 measurement
points, endocardial pressure 10 kPa); Gaussian noise of 0, 1 or 3 % of
RMS(F_d − I) is added to each component of F. For noisy data the likelihood
std equals the noise std; for clean data a fixed sigma = 1e-3 is used.

`run_noise_study.sh` runs `drivers.map` for both cases and the three noise levels, each
case with its own prior from Step 1 (Case 1: gamma = 6.22, delta = 9.85e-3;
Case 2: gamma = 1.457, delta = 1.441e-2), first Newton-CG and then L-BFGS-B,
and builds the tables.

### Command

```bash
bash ellipsoid/run_noise_study.sh --gtol 1e-6 --ftol 1e-12 --maxiter 1000    # ~1 h, serial
```

`--maxiter 1000` is needed: L-BFGS-B takes more than the default of 200
iterations for Case 2 at 0 % noise. To run only part of the study:

```bash
CASES=fibrosis PHASES=newtoncg bash ellipsoid/run_noise_study.sh --gtol 1e-6 --ftol 1e-12 --maxiter 1000
```

### Outputs

In `results/ellipsoid/noise_study/` (change with `OUT=...`):

| File | Content |
|---|---|
| **`table_paper.tex`** | **Table 3** of the paper (`table_paper_standalone.tex` compiles on its own) |
| `tables.tex` | four detailed tables: data and noise, cost, accuracy, agreement of the two methods |
| `<method>/noise_XXX/<case>/metrics_<case>.json` | all settings, costs and errors of one run |
| `<method>/noise_XXX/<case>/map_<case>.xdmf/.h5` | fields (truth, initial guess, MAP, errors) for ParaView and for Fig. 3 |
| `<method>/noise_XXX/<case>/m_map_<method>_<case>.npy` | the MAP point |
| `<method>/noise_XXX/run_<case>.log` | console output |
| `forward/` | files written during data generation |

### Expected results (Table 3)

| Problem | Noise | L-BFGS-B iter. / fwd | Newton-CG iter. / fwd / Hm | e_C^L2 [%] | e_C^core [%] |
|---|---|---|---|---|---|
| Case 1 | 0 % | 93 / 104 | 10 / 11 / 112 | 0.21 | – |
| Case 1 | 1 % | 81 / 87 | 9 / 10 / 106 | 2.15 | – |
| Case 1 | 3 % | 129 / 136 | 9 / 10 / 171 | 3.12 | – |
| Case 2 | 0 % | 243 / 267 | 12 / 13 / 285 | 1.44 | 2.15 |
| Case 2 | 1 % | 119 / 133 | 11 / 12 / 158 | 5.23 | 4.93 |
| Case 2 | 3 % | 67 / 73 | 9 / 10 / 95 | 8.74 | 8.65 |

The errors and the Newton-CG iterations are reproduced. The other counts can
differ slightly between runs, machines or library builds: near the optimum the
objective is flat, so round-off changes which line-search steps are accepted
and how many CG iterations each step takes. Reruns gave, for example, 249 / 274
and 244 / 269 for L-BFGS-B on Case 2 at 0 % noise, and 276–289 Hessian-vector
products for Newton-CG on the same case, with the same MAP points and errors. Wall times and speed-ups depend on the
machine. Both methods reach the same MAP point (max nodal |Δm| < 4 × 10⁻⁶).

**Note:** the drivers also write `dof_coords.csv/.vtk/.xyz` (the measurement points)
into the folder the command is run from.

### Fig. 3 — ground truth and MAP maps

Drawn from the runs above; nothing is recomputed. One row per case:
ground truth, MAP at 0 %, 1 % and 3 % noise (Newton-CG; L-BFGS-B gives the same
MAP points). Each heart is rendered off-screen with PyVista (matplotlib 3D if
PyVista is not installed).

```bash
python -m ellipsoid.plot_maps --root results/ellipsoid/noise_study \
    --out results/ellipsoid/fig_maps.pdf
```

Options: `--errors` also writes |C_MAP − C_true| (`fig_maps_errors.pdf`);
`--clim-linear a b` / `--clim-fibrosis a b` fix the colour range of a row;
`--view`, `--zoom` change the camera.

**Colour scale:** by default each row uses the range of its ground truth
(2–3 kPa and 2–6 kPa). In the paper the two rows share the colour range of the
posterior-sample figure (Fig. 5), so that Figs. 3 and 5 can be compared
directly. That needs the UQ results of Step 4; then:

```bash
python -m ellipsoid.plot_maps --root results/ellipsoid/noise_study \
    --clim-from-uq results/ellipsoid/uq --out results/ellipsoid/fig_maps.pdf
```

---

## Step 4 — Uncertainty quantification and sparse measurements, Cases 1–2 (Sections 3.2–3.3: Figs. 4–8, Table 4)

`drivers/uq.py --mesh ellipsoid` computes the MAP point (inexact Newton-CG), the leading eigenpairs of
the prior-preconditioned data-misfit Hessian (randomized double pass), the
pointwise posterior variance of the Laplace approximation and posterior
samples. All runs use 0 % noise and the priors of Step 1.

`run_uq_study.sh` has two parts:

```bash
bash ellipsoid/run_uq_study.sh run       # UQ runs (~3 h, serial)
bash ellipsoid/run_uq_study.sh figures   # all figures and tables, from the runs
```

| Part | What | Output in `results/ellipsoid/` |
|---|---|---|
| `run` | 64 points, Cases 1 and 2 (500 eigenpairs) | `uq/<case>/` |
| `run` | 32 and 16 points, Case 2 (250 eigenpairs) | `uq_s32/fibrosis/`, `uq_s16/fibrosis/` |
| `figures` | **Fig. 4** eigenvalue spectra | `uq/eigenvalues.pdf` |
| `figures` | **Fig. 5** truth, MAP, posterior samples | `uq/posterior_samples_<case>.pdf` |
| `figures` | **Fig. 6** regional stiffness | `uq/fibrosis/qoi_fibrosis.pdf` |
| `figures` | **Fig. 7** truth, P(C > 4 kPa), std reduction | `uq/fibrosis/uq_regions_fibrosis.pdf` |
| `figures` | **Fig. 8** 16 measurement points | `fig_scarce_s16.pdf` |
| `figures` | **Table 4** 64 / 32 / 16 points | `table_sensors.tex` |
| `figures` | **Fig. 3** with the colour range of Fig. 5 (needs Step 3) | `fig_maps.pdf` |

---

## Step 5 — Case 3, patient-specific LV (Section 3.4: Figs. 9–11, Table 5)

Patient 7 mesh (`data/lv_patient_7_tissue.vtu`): C = 2 kPa in healthy tissue
and 6 kPa in the labelled fibrosis. `drivers/map.py --mesh <vtu>` computes the MAP
point by inexact Newton-CG (output in `map/tissue/`); `drivers/uq.py` reuses it and computes the Laplace approximation
(1100 eigenpairs), the posterior variance, samples and the regional stiffness.
Both use 128 measurement points, p_endo = 3 kPa, 0 % noise and the Case 3 prior
of Step 1 (k = 4, gamma = 2.038, delta = 0.1234).

```bash
bash patient/run_patient.sh run       # MAP (~40 min) and UQ (~40 min), serial
bash patient/run_patient.sh figures   # all figures and tables, from the runs
```

| Part | What | Output in `results/patient/` |
|---|---|---|
| `run` | MAP point | `map/tissue/` |
| `run` | Laplace approximation | `uq/tissue/` |
| `figures` | **Fig. 9** truth and MAP, five views | `fig_lv_views.pdf` |
| `figures` | **Fig. 10** truth, MAP, three posterior samples | `fig_posteriors.pdf` |
| `figures` | **Fig. 11** posterior summary | `fig_uq_panel.pdf` |
| `figures` | **Table 5** MAP cost and errors | `table_patient.tex` |

Figs. 10 and 11 use one camera, turned around the long axis by `AZ` degrees
(default 0): e.g. `AZ=216 bash patient/run_patient.sh figures`.

Table 6 (Section 3.5) summarizes the computational cost of Steps 3–5: its
counts (forward solves, Hessian actions) are in the `metrics*.json` files of
those runs; its wall times depend on the machine.

---

## Tests

```bash
python -m tests.test_prior        # and test_observations, test_model, test_geometry,
python -m tests.test_objective    # test_laplace, test_viz_tables, test_config
bash tests/run_fast.sh            # ~10 min: Taylor test, Case 2 prior, Case 1 MAP, Case 2 UQ
```

The unit tests take seconds to a minute each (`test_laplace`, `test_viz_tables`
and `test_config` do not need dolfinx). `run_fast.sh` reruns four small pieces
of the paper and compares them with `reference/`, a folder of earlier results
with the same layout as `results/` (not in the repository: copy the `results/`
of a full run to `reference/` to create it). `python -m tests.check_regression`
compares a full `results/` with `reference/`: the MAP points, eigenvalues, QoIs
and calibrations within tolerance, the iteration counts up to the run-to-run
variation described in Step 3.
