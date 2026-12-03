"""
drivers/uq.py
-------------
Bayesian UQ (Laplace approximation) of the log-stiffness m = log C, on the
idealized ellipsoid or on any patient LV mesh (.vtu with tissue labels):

  1. MAP point (inexact Newton-CG, or loaded with --map-from)
  2. generalized eigenproblem  H_misfit v = lambda H_prior v  at the MAP
     (randomized double pass, k + p Hessian applies, twice)
  3. Laplace approximation  Gamma_post ~ Gamma_prior - V diag(lambda/(1+lambda)) V^T
     -> pointwise posterior std, variance and std reduction, P(C > C_th), coverage
  4. prior and matching posterior samples; on .vtu meshes also the regional
     statistics (fibrosis / border / healthy) and the regional geometric-mean
     stiffness from --n-qoi-samples samples (the ellipsoid ones are computed
     afterwards by ellipsoid/uq_qoi.py and ellipsoid/uq_regions.py)

Defaults from configs/uq_ellipsoid.json (--mesh ellipsoid) or configs/uq_patient.json
(--mesh <file>.vtu); options on the command line win. On the ellipsoid, --gamma and
--delta default to the calibrated prior of the case (case_priors in the config).

    python -m drivers.uq --mesh ellipsoid --case fibrosis --data-noise 0 --k-eig 500
    python -m drivers.uq --vtu data/lv_patient_7_tissue.vtu --num-nodes 128 --load -3 \\
        --order 4 --gamma 2.038 --delta 0.1234 --k-eig 1100 \\
        --map-from results/patient/map/tissue/m_map_newtoncg_tissue.npy

OUTPUTS in <output-dir>/<case>/:
    uq_<case>.xdmf/.h5      truth, MAP, prior/posterior std, variance and std reduction,
                            P(C > C_th), credible z, regions, eigenvectors, samples
    uq_<case>.npz           eigenvalues, eigenvectors, variances, MAP, truth, samples,
                            region codes, node weights, measurement-point coordinates
    eigenvalues_<case>.txt/.png, metrics_uq_<case>.json, m_map_<case>.npy
    .vtu meshes: regions_<case>.json, table_regions_<case>.tex, qoi_<case>.json/.tex
Serial only.
"""

import argparse
import json
import time
from pathlib import Path

from mpi4py import MPI
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import ndtr
import dolfinx.fem.petsc  # noqa: F401
from dolfinx import fem
from dolfinx.io import XDMFFile

from cardiac_uq.config import parse_args
from cardiac_uq.geometry import load_geometry
from cardiac_uq.inverse import build_problem, synthetic_data
from cardiac_uq.laplace import LowRankLaplace, generalized_eigenpairs
from cardiac_uq.metrics import metrics_style, region_code, sphere_regions, tissue_regions
from cardiac_uq.optimize import run_newtoncg
from cardiac_uq.tables import booktabs

if MPI.COMM_WORLD.size > 1:
    raise RuntimeError("drivers.uq is serial-only.")


def build_parser():
    p = argparse.ArgumentParser(description="Laplace-approximation UQ of m = log C "
                                            "(ellipsoid or patient .vtu)")
    a = p.add_argument
    a("--mesh", "--vtu", dest="mesh", default="ellipsoid",
      help="'ellipsoid' or an LV .vtu with the cell field 'tissue'")
    a("--config", default=None, help="JSON with the defaults (see configs/)")
    a("--fiber-vtu", default=None, help="patient fibres from this .vtu (default: rule-based)")
    # truth
    a("--case", "--truth", dest="case", choices=["linear", "inclusion", "fibrosis", "tissue"])
    a("--truth-space", choices=["P1", "DG0"], help="space of the 'tissue' truth")
    a("--c-healthy", type=float)
    a("--fibrosis-factor", type=float)
    # measurement points
    a("--num-nodes", type=int)
    a("--min-dist", type=float)
    # prior
    a("--gamma", type=float)
    a("--delta", type=float)
    a("--case-priors", type=json.loads,
      help='JSON {"case": [gamma, delta]}: prior used when --gamma/--delta are not given')
    a("--order", type=int, choices=[2, 4])
    a("--prior-fiber-ratio", type=float)
    a("--C0", type=float)
    # likelihood and data noise
    a("--noise-std", type=float)
    a("--data-noise", type=float)
    a("--data-noise-seed", type=int)
    a("--match-noise-std", action=argparse.BooleanOptionalAction)
    a("--misfit-weight", choices=["pointwise", "legacy"])
    # forward problem
    a("--load", type=float)
    a("--kappa", type=float)
    a("--load-steps", type=int)
    a("--newton-maxit", type=int)
    a("--linear-solver", choices=["lu", "mumps"])
    a("--data-linear-solver", choices=["default", "mumps"])
    a("--step-cutting", action=argparse.BooleanOptionalAction)
    a("--min-dlam", type=float)
    # MAP
    a("--map-from", help="MAP (m = log C, .npy) to load instead of solving for it")
    a("--gtol", type=float)
    a("--ftol", type=float)
    a("--maxiter", type=int)
    a("--cg-maxiter", type=int)
    a("--cg-tol", type=float)
    a("--C-bounds", type=float, nargs=2)
    a("--C-init-range", type=float, nargs=2)
    a("--init-seed", type=int)
    # eigenproblem and posterior
    a("--k-eig", type=int, help="eigenpairs to keep")
    a("--oversampling", type=int)
    a("--eig-seed", type=int)
    a("--check-eig", type=int, help="residual check of the first N eigenpairs (0 = skip)")
    a("--eigvec-ids", type=int, nargs="+", help="eigenvectors (1-based) written to the XDMF")
    a("--n-samples", type=int, help="prior/posterior sample fields written to the XDMF")
    a("--sample-seed", type=int)
    a("--n-qoi-samples", type=int, help="samples for the regional stiffness (.vtu; 0 = skip)")
    a("--qoi-seed", type=int)
    a("--c-th", type=float, help="threshold for P(C > C_th) [kPa]")
    a("--var-block", type=int, help="right-hand sides per block for the prior variance")
    a("--stress", action="store_true")
    a("--verbose-forward", action="store_true")
    a("--output-dir")
    return p


args = parse_args(build_parser(), "uq")
CASE = args.case
if args.gamma is None or args.delta is None:
    key = "fibrosis" if CASE == "inclusion" else CASE
    if key not in (args.case_priors or {}):
        raise SystemExit(f"no --gamma/--delta given and no prior for case {CASE!r} in the config")
    g, d = args.case_priors[key]
    args.gamma = g if args.gamma is None else args.gamma
    args.delta = d if args.delta is None else args.delta
if args.noise_std <= 0:
    raise SystemExit("--noise-std must be > 0")
if args.map_from and not Path(args.map_from).exists():
    raise SystemExit(f"MAP file not found: {args.map_from}  (run drivers.map first, "
                     "or leave out --map-from to solve the MAP here)")

OUT = Path(args.output_dir) / CASE
OUT.mkdir(parents=True, exist_ok=True)

# =============================================================================
# geometry, problem, regions
# =============================================================================

geo = load_geometry(args.mesh, fiber_vtu=args.fiber_vtu)
TISSUE = metrics_style(geo) == "tissue"     # fibrosis labels -> Case 3 regions and QoIs
P = build_problem(geo, args)
obj, prior, Va = P.obj, P.prior, P.Va
LO, HI = P.bounds
n = prior.ndofs
w_node = prior.M_lump                      # lumped volume weights, as the prior

if TISSUE:
    regions, frac_dof, _ = tissue_regions(geo, Va)
    codes = region_code(regions, ["healthy", "border", "fibrosis"])
    regions["all"] = np.ones(n, bool)
    REGION_LABEL = {"fibrosis": "Fibrosis", "border": "Border", "healthy": "Healthy",
                    "all": "Whole LV"}
else:
    regions = sphere_regions(Va)
    codes = region_code(regions, ["healthy", "transition", "core"])
    frac_dof = None


def va_function(name, arr):
    f = fem.Function(Va, name=name)
    f.x.array[:] = arr
    f.x.scatter_forward()
    return f


def wmean(x, mask):
    w = w_node[mask]
    return float(w @ x[mask] / w.sum())


def plot_eigenvalues(lam, path, title):
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                                        "TeX Gyre Termes", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 10})
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    idx = np.arange(1, len(lam) + 1)
    pos = lam > 0
    ax.semilogy(idx[pos], lam[pos], "o", ms=3.5, color="#1f3b8c")
    ax.axhline(1.0, color="k", lw=1.0)
    ax.set_xlabel("index $i$")
    ax.set_ylabel(r"eigenvalue $\lambda_i$")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, len(lam) + 1)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# =============================================================================
# 1. data + MAP
# =============================================================================

t_all = time.perf_counter()
print("\n" + "=" * 70)
print(f" UQ  |  case = {CASE}   mesh: {args.mesh}   config: {args.config}")
print(f"  prior: gamma={prior.gamma:.4g}, delta={prior.delta:.4g}, beta={prior.beta:.4g}, "
      f"m0=log({args.C0}), order {prior.order}, fibre ratio={args.prior_fiber_ratio:g}")
print(f"  {n} parameter dofs, {P.n_points} measurement points, p_endo = {-args.load:g} kPa")
print("  regions (P1 nodes): " + ", ".join(f"{k} {int(v.sum())}" for k, v in regions.items()
                                         if k != "all"))
print("=" * 70)

Fd_clean, CC, m_true = synthetic_data(P, CASE, args, Path(args.output_dir))
noise = P.observe(Fd_clean)
Fd_obs = noise.pop("Fd_obs")
C_true = np.exp(m_true)

if args.map_from:
    m_map = np.load(args.map_from)
    if m_map.shape != (n,):
        raise RuntimeError(f"--map-from has shape {m_map.shape}, expected ({n},)")
    print(f"  MAP loaded from {args.map_from}")
    map_info = dict(source=args.map_from)
else:
    print("\n--- MAP by inexact Newton-CG ---")
    x0 = np.clip(np.log(np.random.RandomState(args.init_seed).uniform(*args.C_init_range, n)),
                 LO, HI)
    m_map, _, info = run_newtoncg(obj, x0, P.bounds, args.gtol, args.ftol, args.maxiter,
                                  args.cg_tol, args.cg_maxiter)
    map_info = dict(source="newtoncg", wall_time_s=info["wall_time_s"],
                    n_forward=info["n_forward"], n_hessvec=info["n_hessvec"],
                    stop_reason=info["stop_reason"])
    print(f"  MAP: {map_info}")
np.save(OUT / f"m_map_{CASE}.npy", m_map)

J_map = obj.eval_J(m_map)               # sets uh, m_fun, lmbda at the MAP
g_map = obj.eval_grad(m_map)
n_bound = int(np.sum((m_map <= LO + 1e-10) | (m_map >= HI - 1e-10)))
print(f"  J(MAP) = {J_map:.4e} (Phi = {obj.Jd:.4e}), ||g||_inf = {np.abs(g_map).max():.2e}, "
      f"nodes at bounds: {n_bound}")
if n_bound:
    print("  WARNING: active bounds -> the Laplace approximation is not exact at those nodes.")
if np.abs(g_map).max() > 1e-4:
    print("  WARNING: gradient at the MAP is not small -- is it the MAP of THIS problem "
          "(same prior, load, measurement points, noise)?")

# =============================================================================
# 2. generalized eigenproblem  H_misfit v = lambda H_prior v  at the MAP
# =============================================================================

print(f"\n--- generalized eigenproblem (k = {args.k_eig}, p = {args.oversampling}) ---")
lam, U, eig = generalized_eigenpairs(obj.misfit_hessian(), prior, args.k_eig, args.oversampling,
                                    args.eig_seed, n_check=args.check_eig, report_every=20)
k = eig["k"]
if eig["n_negative"]:
    print(f"  {eig['n_negative']} negative eigenvalues (min {eig['lambda_min_raw']:.2e}) set to 0 "
          "(indefinite full misfit Hessian / round-off)")
print(f"  done in {eig['wall_time_s']:.0f} s, {eig['n_solver_applies']} Hessian applies")
print(f"  lambda_1 = {lam[0]:.3e},  lambda_k = {lam[-1]:.3e}")
print(f"  # lambda > 1: {int(np.sum(lam > 1))},  sum lambda/(1+lambda) = "
      f"{np.sum(lam / (1 + lam)):.1f}  (effective data-informed parameters)")
if lam[-1] > 0.1:
    print(f"  WARNING: lambda_k = {lam[-1]:.2f} > 0.1 -- spectrum truncated too early; "
          "increase --k-eig.")
if eig["residuals"]:
    print(f"  eigen-residuals ||A u - lambda B u|| / ||lambda B u|| (first {len(eig['residuals'])}): "
          + ", ".join(f"{r:.1e}" for r in eig["residuals"]))
print(f"  B-orthonormality (first 10): max|U^T B U - I| = {eig['b_orth_error']:.1e}")

np.savetxt(OUT / f"eigenvalues_{CASE}.txt", lam, header="generalized eigenvalues, descending")
plot_eigenvalues(lam, OUT / f"eigenvalues_{CASE}.png",
                 f"{CASE}, {100 * args.data_noise:g}% noise")

# =============================================================================
# 3. Laplace approximation: pointwise quantities
# =============================================================================

print("\n--- posterior (Laplace approximation) ---")
t0 = time.perf_counter()
prior_var = prior.pointwise_variance(args.var_block)
print(f"  exact prior variance ({n} dofs) in {time.perf_counter() - t0:.0f} s")
post = LowRankLaplace(prior, m_map, lam, U)
post_var, n_negvar = post.pointwise_variance(prior_var)
prior_std, post_std = np.sqrt(prior_var), np.sqrt(post_var)
var_red = 1.0 - post_var / prior_var
std_red = 1.0 - post_std / prior_std
z_post = np.abs(m_true - m_map) / np.maximum(post_std, 1e-12)
z_prior = np.abs(m_true - P.M0) / prior_std
p_exceed = ndtr((m_map - np.log(args.c_th)) / np.maximum(post_std, 1e-12))
C_map = np.exp(m_map)
cover_post, cover_prior = float(np.mean(z_post <= 1.96)), float(np.mean(z_prior <= 1.96))
print(f"  prior std of m:     [{prior_std.min():.3f}, {prior_std.max():.3f}]")
print(f"  posterior std of m: [{post_std.min():.3f}, {post_std.max():.3f}]"
      + (f"  ({n_negvar} negative variances clipped)" if n_negvar else ""))
print(f"  variance reduction: mean {var_red.mean():.3f}, "
      f"range [{var_red.min():.3f}, {var_red.max():.3f}]")
print(f"  truth inside pointwise 95% band: posterior {100 * cover_post:.1f}% of nodes, "
      f"prior {100 * cover_prior:.1f}%")

# ellipsoid: plain nodal means per sphere region (as in the paper runs)
region_stats = None if TISSUE else {
    name: dict(n=int(mask.sum()), post_std=float(post_std[mask].mean()),
               var_reduction=float(var_red[mask].mean()))
    for name, mask in regions.items() if mask.any()}

# .vtu meshes: volume-weighted regional statistics, table and JSON (Case 3)
stats = None
if TISSUE:
    stats = {}
    for name, mask in regions.items():
        if not mask.any():
            continue
        dC = C_map[mask] - C_true[mask]
        w = w_node[mask]
        stats[name] = dict(
            n_nodes=int(mask.sum()),
            C_rel_L2=float(np.sqrt(np.sum(w * dC ** 2) / np.sum(w * C_true[mask] ** 2))),
            prior_std=wmean(prior_std, mask), post_std=wmean(post_std, mask),
            var_reduction=wmean(var_red, mask), std_reduction=wmean(std_red, mask),
            coverage95=wmean((z_post <= 1.96).astype(float), mask),
            coverage95_prior=wmean((z_prior <= 1.96).astype(float), mask),
            mean_P_exceed=wmean(p_exceed, mask))
    print(f"  {'region':<10s} {'nodes':>6s} {'eL2[%]':>7s} {'s_prior':>8s} {'s_post':>7s} "
          f"{'VR':>6s} {'SR':>6s} {'cov[%]':>7s} {'covPr[%]':>8s} {'P(C>th)':>8s}")
    for name, s in stats.items():
        print(f"  {REGION_LABEL[name]:<10s} {s['n_nodes']:6d} {100 * s['C_rel_L2']:7.2f} "
              f"{s['prior_std']:8.3f} {s['post_std']:7.3f} {s['var_reduction']:6.3f} "
              f"{s['std_reduction']:6.3f} {100 * s['coverage95']:7.1f} "
              f"{100 * s['coverage95_prior']:8.1f} {s['mean_P_exceed']:8.3f}")
    print(f"  (volume-weighted; SR = std reduction 1 - s_post/s_prior; "
          f"P with C_th = {args.c_th:g} kPa)")
    rows = []
    for name in ["fibrosis", "border", "healthy", "all"]:
        if name in stats:
            s = stats[name]
            if name == "all":
                rows.append(r"\midrule")
            rows.append(f"{REGION_LABEL[name]:<9s} & ${100 * s['C_rel_L2']:.2f}$ & "
                        f"${s['post_std']:.3f}$ & ${s['std_reduction']:.3f}$ & "
                        f"${100 * s['coverage95']:.1f}$ \\\\")
    (OUT / f"table_regions_{CASE}.tex").write_text(booktabs(
        "lcccc", rows, table_env=False,
        header=r"Region & $e_C^{L^2}$ [\%] & $\bar s_{\mathrm{post}}$ & Std.\ red. & Coverage [\%]",
        comment="Regional summary, Case 3 -- requires \\usepackage{booktabs}"))
    (OUT / f"regions_{CASE}.json").write_text(json.dumps(dict(c_th=args.c_th, stats=stats),
                                                         indent=2))

# =============================================================================
# 4. samples (fields) and, on .vtu meshes, regional quantities of interest
# =============================================================================

print(f"\n--- {args.n_samples} prior / posterior samples ---")
rng_s = np.random.default_rng(args.sample_seed)
prior_samples, post_samples = [], []
for s in range(args.n_samples):
    z = prior.sample(rng_s)
    prior_samples.append(P.m0_vec + z)
    post_samples.append(post.sample(z))
    print(f"  sample {s + 1}: posterior C in [{np.exp(post_samples[-1]).min():.2f}, "
          f"{np.exp(post_samples[-1]).max():.2f}] kPa")

qoi = None
if TISSUE and args.n_qoi_samples > 0 and regions["fibrosis"].any() and regions["healthy"].any():
    fib, hea = regions["fibrosis"], regions["healthy"]

    def geo_means(m_rows):
        m_rows = np.atleast_2d(m_rows)
        qf = np.exp(m_rows[:, fib] @ w_node[fib] / w_node[fib].sum())
        qh = np.exp(m_rows[:, hea] @ w_node[hea] / w_node[hea].sum())
        return {"fibrosis": qf, "healthy": qh, "ratio": qf / qh}

    print(f"\n--- regional geometric-mean stiffness ({args.n_qoi_samples} samples) ---")
    rng_q = np.random.default_rng(args.qoi_seed)
    q_post = {k_: [] for k_ in ("fibrosis", "healthy", "ratio")}
    q_prior = {k_: [] for k_ in ("fibrosis", "healthy", "ratio")}
    for _ in range(args.n_qoi_samples):
        z = prior.sample(rng_q)
        for k_, val in geo_means(post.sample(z)).items():
            q_post[k_].append(float(val[0]))
        for k_, val in geo_means(P.m0_vec + z).items():
            q_prior[k_].append(float(val[0]))
    q_true = {k_: float(v_[0]) for k_, v_ in geo_means(m_true).items()}
    q_map = {k_: float(v_[0]) for k_, v_ in geo_means(m_map).items()}
    qoi = {}
    print(f"  {'QoI':<9s} {'truth':>7s} {'MAP':>7s} {'mean':>7s} {'post 95% CI':>18s} "
          f"{'prior 95% CI':>18s} {'in CI':>6s}")
    for k_ in ("fibrosis", "healthy", "ratio"):
        a_ = np.array(q_post[k_])
        b_ = np.array(q_prior[k_])
        lo_, hi_ = np.percentile(a_, [2.5, 97.5])
        plo, phi = np.percentile(b_, [2.5, 97.5])
        inside = bool(lo_ <= q_true[k_] <= hi_)
        qoi[k_] = dict(truth=q_true[k_], map=q_map[k_], mean=float(a_.mean()),
                       q025=float(lo_), q975=float(hi_), prior_q025=float(plo),
                       prior_q975=float(phi), truth_in_95CI=inside)
        print(f"  {k_:<9s} {q_true[k_]:7.3f} {q_map[k_]:7.3f} {a_.mean():7.3f} "
              f"[{lo_:6.3f}, {hi_:6.3f}] [{plo:6.3f}, {phi:6.3f}] {'yes' if inside else 'NO':>6s}")
    (OUT / f"qoi_{CASE}.json").write_text(json.dumps(dict(n_samples=args.n_qoi_samples,
                                                          qoi=qoi), indent=2))
    tex = {"fibrosis": r"\bar C_{\mathrm{fib}}", "healthy": r"\bar C_{\mathrm{healthy}}",
           "ratio": r"\bar C_{\mathrm{fib}}/\bar C_{\mathrm{healthy}}"}
    (OUT / f"qoi_{CASE}.tex").write_text("\n".join(
        f"${tex[k_]} = {q['mean']:.2f}\\;[{q['q025']:.2f},\\,{q['q975']:.2f}]$ "
        f"(truth ${q['truth']:.2f}$)" for k_, q in qoi.items()) + "\n")

# =============================================================================
# outputs
# =============================================================================

fields = [va_function("m_true", m_true), va_function("C_true", C_true),
          va_function("m_map", m_map), va_function("C_map", C_map),
          va_function("C_rel_error", np.abs(C_map - C_true) / C_true),
          va_function("m_prior_std", prior_std), va_function("m_post_std", post_std),
          va_function("variance_reduction", var_red), va_function("std_reduction", std_red),
          va_function("prob_C_above_threshold", p_exceed), va_function("credible_z", z_post),
          va_function("region", codes)]
if frac_dof is not None:
    fields.append(va_function("fibrosis_fraction", frac_dof))
for i in args.eigvec_ids:
    if 1 <= i <= k:
        u_ = U[:, i - 1]
        fields.append(va_function(f"eigvec_{i:03d}", u_ / np.abs(u_).max()))
for s, (mp, mq) in enumerate(zip(prior_samples, post_samples), start=1):
    fields += [va_function(f"m_prior_sample_{s}", mp), va_function(f"C_prior_sample_{s}", np.exp(mp)),
               va_function(f"m_post_sample_{s}", mq), va_function(f"C_post_sample_{s}", np.exp(mq))]
with XDMFFile(MPI.COMM_WORLD, str(OUT / f"uq_{CASE}.xdmf"), "w") as xf:
    xf.write_mesh(P.domain)
    for f_ in fields:
        xf.write_function(f_)
    if geo.tissue is not None:
        xf.write_function(geo.tissue)

np.savez(OUT / f"uq_{CASE}.npz", eigvals=lam, eigvecs=U, prior_var=prior_var,
         post_var=post_var, m_map=m_map, m_true=m_true, region_code=codes,
         w_node=w_node, sensor_xyz=np.asarray(P.coords, float),
         prior_samples=np.array(prior_samples), post_samples=np.array(post_samples))

metrics = dict(
    case=CASE, settings=vars(args),
    prior=dict(gamma=prior.gamma, delta=prior.delta, beta=prior.beta, m0=P.M0,
               order=prior.order),
    data=dict(sigma_data=noise["sigma_data"], sigma_lik=noise["noise_std_likelihood"],
              n_obs=int(Fd_obs.size), n_measurement_points=P.n_points),
    map=map_info | dict(J=float(J_map), Phi=float(obj.Jd), grad_inf=float(np.abs(g_map).max()),
                        n_at_bounds=n_bound,
                        C_rel_L2_nodal=float(np.linalg.norm(C_map - C_true) /
                                             np.linalg.norm(C_true))),
    eig=dict(k=int(k), p=args.oversampling, n_hessian_applies=eig["n_hessian_applies"],
             wall_time_s=eig["wall_time_s"],
             lambda_first=float(lam[0]), lambda_last=float(lam[-1]),
             n_gt_1=int(np.sum(lam > 1)), n_gt_0p1=int(np.sum(lam > 0.1)),
             eff_dof=post.eff_dof, n_negative_clipped=eig["n_negative"],
             residuals=eig["residuals"]),
    posterior=dict(prior_std_range=[float(prior_std.min()), float(prior_std.max())],
                   post_std_range=[float(post_std.min()), float(post_std.max())],
                   var_reduction_mean=float(var_red.mean()),
                   coverage95_post=cover_post, coverage95_prior=cover_prior,
                   n_negative_variance_clipped=n_negvar, regions=region_stats),
    regions=stats, qoi=qoi,
    total_wall_time_s=time.perf_counter() - t_all,
)
with open(OUT / f"metrics_uq_{CASE}.json", "w") as f_:
    json.dump(metrics, f_, indent=2, default=float)

print(f"\nDone in {metrics['total_wall_time_s']:.0f} s. Outputs in {OUT.resolve()}")
