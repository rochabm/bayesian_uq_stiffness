"""
drivers/map.py
--------------
MAP estimate of the log-stiffness m = log C from synthetic data, on the idealized
ellipsoid or on any patient LV mesh (.vtu with tissue labels).

    m_MAP = argmin_m  J(m) = Phi(m) + 1/2 (m - m0)^T H_prior (m - m0)
    Phi(m) = 1/(2 sigma^2) sum_j || F_j(m) - Fd_j ||_F^2     (measurement points j)
    BiLaplacian prior (order 2 or 4),  m0 = log C0,  bounds C in --C-bounds

Defaults come from configs/map_ellipsoid.json (--mesh ellipsoid) or
configs/map_patient.json (--mesh <file>.vtu); any option on the command line wins,
and --config FILE uses another file.

    python -m drivers.map --mesh ellipsoid                       # Cases 1 and 2
    python -m drivers.map --mesh ellipsoid --cases fibrosis --methods newtoncg
    python -m drivers.map --mesh data/lv_patient_7_tissue.vtu    # Case 3 truth (tissue)
    python -m drivers.map --mesh data/Patient_X.vtu --cases tissue linear

True fields (--cases): linear, inclusion (= fibrosis, ellipsoid coordinates), tissue
(.vtu labels; --truth-space P1 or DG0). Methods (--methods): lbfgsb, newtoncg; both
start from the same initial guess.

Error metrics: regions core/transition/healthy of the Case 2 inclusion (Tables 3-4),
or fibrosis/border/healthy from the tissue labels if the mesh has fibrosis (Table 5);
see cardiac_uq/metrics.py.

OUTPUTS per case in <output-dir>/<case>/:
    map_<case>.xdmf/.h5          m and C (true, init, each method, "map" = Newton-CG if
                                 run), errors, displacements, prior std, measurement cells
    metrics_<case>.json          errors and costs per method
    m_map_<method>_<case>.npy    MAP estimates (drivers.uq --map-from)
    history_<method>_<case>.txt, convergence_<case>.png
and <output-dir>/summary.csv, <output-dir>/forward/ (data generation, unless
$OUTPUT_DIR is set). Serial only.
"""

import argparse
import json
from pathlib import Path

from mpi4py import MPI
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dolfinx.fem.petsc  # noqa: F401
from dolfinx import fem
from dolfinx.io import XDMFFile

from cardiac_uq.config import parse_args
from cardiac_uq.geometry import load_geometry
from cardiac_uq.inverse import build_problem, synthetic_data
from cardiac_uq.metrics import Metrics, metrics_style, region_code
from cardiac_uq.optimize import proj_grad_inf, run_lbfgsb, run_newtoncg, save_history

if MPI.COMM_WORLD.size > 1:
    raise RuntimeError("drivers.map is serial-only (numpy indexing assumes no ghosts).")


def build_parser():
    p = argparse.ArgumentParser(description="MAP estimate of m = log C (ellipsoid or patient .vtu)")
    a = p.add_argument
    a("--mesh", "--vtu", dest="mesh", default="ellipsoid",
      help="'ellipsoid' or an LV .vtu with the cell field 'tissue'")
    a("--config", default=None, help="JSON with the defaults (see configs/)")
    a("--fiber-vtu", default=None, help="patient fibres from this .vtu (default: rule-based)")
    # truth and methods
    a("--cases", "--truth", dest="cases", nargs="+",
      choices=["linear", "inclusion", "fibrosis", "tissue"])
    a("--methods", nargs="+", choices=["lbfgsb", "newtoncg"])
    a("--truth-space", choices=["P1", "DG0"], help="space of the 'tissue' truth")
    a("--c-healthy", type=float, help="C in healthy tissue [kPa] ('tissue' truth)")
    a("--fibrosis-factor", type=float, help="C in fibrosis = factor * c_healthy")
    # measurement points
    a("--num-nodes", type=int)
    a("--min-dist", type=float, help="minimum distance between measurement points")
    # prior
    a("--gamma", type=float)
    a("--delta", type=float)
    a("--order", type=int, choices=[2, 4], help="covariance A^-order (2 or 4)")
    a("--prior-fiber-ratio", type=float, help="fibre / cross-fibre correlation ratio")
    a("--C0", type=float, help="prior mean in kPa (m0 = log C0)")
    # likelihood and data noise
    a("--noise-std", type=float, help="likelihood std (unless --match-noise-std)")
    a("--data-noise", type=float, help="data noise std, fraction of RMS(Fd - I)")
    a("--data-noise-seed", type=int)
    a("--match-noise-std", action=argparse.BooleanOptionalAction,
      help="likelihood std = data noise std")
    a("--misfit-weight", choices=["pointwise", "legacy"])
    # forward problem
    a("--load", type=float, help="endocardial pressure [kPa]")
    a("--kappa", type=float)
    a("--load-steps", type=int)
    a("--newton-maxit", type=int)
    a("--linear-solver", choices=["lu", "mumps"])
    a("--data-linear-solver", choices=["default", "mumps"],
      help="linear solver of the data generation ('default' = PETSc default)")
    a("--step-cutting", action=argparse.BooleanOptionalAction)
    a("--min-dlam", type=float, help="smallest load-factor step with --step-cutting")
    # optimization
    a("--gtol", type=float)
    a("--ftol", type=float)
    a("--maxiter", type=int)
    a("--cg-maxiter", type=int)
    a("--cg-tol", type=float)
    a("--C-bounds", type=float, nargs=2)
    a("--C-init-range", type=float, nargs=2)
    a("--init-seed", type=int)
    a("--no-prior-std", action="store_true",
      help="skip the exact prior pointwise std (dense, small meshes only)")
    a("--stress", action="store_true", help="stress post-processing of the data generation")
    a("--verbose-forward", action="store_true")
    a("--verbose-newton", action=argparse.BooleanOptionalAction)
    a("--output-dir")
    return p


args = parse_args(build_parser(), "map")
OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)

# =============================================================================
# geometry, problem, metrics
# =============================================================================

geo = load_geometry(args.mesh, fiber_vtu=args.fiber_vtu)
STYLE = metrics_style(geo)          # sphere regions, or tissue labels if any fibrosis
prob = build_problem(geo, args)
met = Metrics(prob, STYLE)
obj, prior, Va, V = prob.obj, prob.prior, prob.Va, prob.V
LO, HI = prob.bounds


def evaluate_point(x, label):
    """Forward/adjoint at x; objective values and a copy of u."""
    J_val = obj.eval_J(x)
    g = obj.eval_grad(x)
    u_copy = fem.Function(V, name=f"displacement_{label}")
    u_copy.x.array[:] = prob.uh.x.array
    return dict(J=float(J_val), Phi=float(obj.Jd), J_prior=float(obj.Jp),
                proj_grad_inf=proj_grad_inf(x, g, prob.bounds),
                grad_inf=float(np.abs(g).max())), u_copy


def va_function(name, arr):
    f = fem.Function(Va, name=name)
    f.x.array[:] = arr
    f.x.scatter_forward()
    return f


def param_fields(tag, m_arr, m_true=None):
    C_arr = np.exp(m_arr)
    out = [va_function(f"m_{tag}", m_arr), va_function(f"C_{tag}", C_arr)]
    if m_true is not None:
        C_true = np.exp(m_true)
        out += [va_function(f"C_abs_error_{tag}", np.abs(C_arr - C_true)),
                va_function(f"C_rel_error_{tag}", np.abs(C_arr - C_true) / C_true),
                va_function(f"m_abs_error_{tag}", np.abs(m_arr - m_true))]
    return out


def plot_convergence(path, case, hists):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    styles = {"lbfgsb": (".-", "L-BFGS-B"), "newtoncg": ("o-", "Newton-CG")}
    for method, hist in hists.items():
        st, lab = styles[method]
        it = [h["iter"] for h in hist]
        Jv = [h["J"] for h in hist]
        axes[0].semilogy(it, Jv, st, label=lab, markersize=4)
        axes[1].semilogy(it, [max(h["pgrad"], 1e-30) for h in hist], st, label=lab, markersize=4)
        axes[2].semilogy([h["n_forward"] for h in hist], Jv, st, label=lab, markersize=4)
    axes[0].set(xlabel="outer iteration", ylabel=r"$\mathcal{J}(m)$", title="cost")
    axes[1].set(xlabel="outer iteration", ylabel=r"$\|P(m-g)-m\|_\infty$",
                title="projected gradient")
    axes[2].set(xlabel="nonlinear forward solves", ylabel=r"$\mathcal{J}(m)$",
                title="cost vs forward solves")
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle(f"MAP convergence ($m=\\log C$) — {case}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# prior std + initial guess (the same for all methods and cases)
# =============================================================================

prior_std = None if args.no_prior_std else prior.pointwise_std(max_dofs=6000)
x0 = np.log(np.random.RandomState(args.init_seed).uniform(*args.C_init_range, prior.ndofs))
x0 = np.clip(x0, LO, HI)

print("\n" + "=" * 70)
print(f" MAP  (m = log C)   mesh: {args.mesh}   config: {args.config}")
print(f"  cases={args.cases}  methods={args.methods}  metrics: {STYLE} regions")
print(f"  prior: m0 = log({args.C0}) = {prob.M0:.4f}, gamma={prior.gamma:.4g}, "
      f"delta={prior.delta:.4g}, beta={prior.beta:.4g}, order {prior.order}, "
      f"fibre ratio {args.prior_fiber_ratio:g}")
if prior_std is not None:
    s_avg = np.sqrt(np.mean(prior_std ** 2))
    print(f"  prior pointwise std of m: [{prior_std.min():.3f}, {prior_std.max():.3f}], "
          f"volume-avg {s_avg:.3f}")
if met.tissue_info is not None:
    ti = met.tissue_info
    print(f"  fibrosis: {ti['n_cells_fibrosis']} cells, {100 * ti['fibrosis_fraction']:.1f}% "
          f"of the LV, equivalent radius {ti['fibrosis_equiv_radius']:.1f}")
print("  regions (P1 nodes): " + ", ".join(f"{k} {int(v.sum())}" for k, v in met.regions.items()))
print(f"  likelihood: {args.misfit_weight}, noise_std={args.noise_std}, "
      f"points={prob.n_points} (min dist {args.min_dist})")
print(f"  data noise: {100 * args.data_noise:g}% of RMS(Fd-I), seed={args.data_noise_seed}")
print(f"  forward: load={args.load}, kappa={args.kappa}, load_steps={args.load_steps}, "
      f"{args.linear_solver}" + (", step cutting" if args.step_cutting else ""))
print(f"  bounds: C in {args.C_bounds} kPa  (m in [{LO:.4f}, {HI:.4f}])")
print(f"  init:   C ~ U{tuple(args.C_init_range)} kPa, seed={args.init_seed}")
print(f"  gtol={args.gtol}  ftol={args.ftol}  maxiter={args.maxiter}")
print("=" * 70 + "\n")

summary_rows = []
settings_extra = {"m0": prob.M0, "beta": prior.beta, "n_param_dofs": prior.ndofs,
                  "n_sensors": prob.n_points, "n_measurement_points": prob.n_points,
                  "volume_mesh": prob.obs.volume,
                  "n_nodes_per_region": {k: int(v.sum()) for k, v in met.regions.items()}}
if met.tissue_info is not None:
    settings_extra |= {k: met.tissue_info[k] for k in ("fibrosis_volume", "fibrosis_equiv_radius")}

for case in args.cases:
    print("\n" + "#" * 70 + f"\n# CASE: {case}\n" + "#" * 70)
    case_dir = OUT / case
    case_dir.mkdir(parents=True, exist_ok=True)

    Fd_clean, CC, m_true = synthetic_data(prob, case, args, OUT)
    noise = prob.observe(Fd_clean)
    Fd_obs = noise.pop("Fd_obs")
    C_true = np.exp(m_true)
    print(f"  C_true in [{C_true.min():.3f}, {C_true.max():.3f}] kPa, "
          f"max|m_true - m0| = {np.abs(m_true - prob.M0).max():.3f}")

    obj.reset()
    true_obj, u_true = evaluate_point(m_true, "true")
    init_obj, u_init = evaluate_point(x0, "init")
    metrics = {
        "case": case,
        "settings": vars(args) | settings_extra | {"n_obs": int(Fd_obs.size)},
        "data_noise": noise,
        "true": true_obj,
        "init": init_obj | met.param(x0, m_true) | met.state(u_init, u_true, Fd_clean),
    }

    results, hists = {}, {}
    for method in args.methods:
        print(f"\n=== {case}: {method} (same initial guess) ===")
        if method == "lbfgsb":
            x_opt, hist, info = run_lbfgsb(obj, x0, prob.bounds, args.gtol, args.ftol,
                                           args.maxiter)
        else:
            x_opt, hist, info = run_newtoncg(obj, x0, prob.bounds, args.gtol, args.ftol,
                                             args.maxiter, args.cg_tol, args.cg_maxiter,
                                             verbose=args.verbose_newton)
        hists[method] = hist
        save_history(case_dir / f"history_{method}_{case}.txt", hist)
        np.save(case_dir / f"m_map_{method}_{case}.npy", x_opt)
        obj_vals, u_opt = evaluate_point(x_opt, method)
        m = info | obj_vals | met.param(x_opt, m_true) | met.state(u_opt, u_true, Fd_clean)
        metrics[method] = m
        results[method] = (x_opt, u_opt)
        summary_rows.append({"case": case, "method": method} | m)

    if len(results) == 2:
        dm_methods = results["lbfgsb"][0] - results["newtoncg"][0]
        dC_methods = np.exp(results["lbfgsb"][0]) - np.exp(results["newtoncg"][0])
        metrics["lbfgsb_vs_newtoncg"] = {
            "m_max_abs_diff": float(np.abs(dm_methods).max()),
            "C_max_abs_diff": float(np.abs(dC_methods).max()),
        }

    # --- XDMF + H5 -----------------------------------------------------------
    fields = (param_fields("true", m_true) + param_fields("init", x0, m_true)
              + [va_function("m_prior_mean", prob.m0_vec), u_true,
                 prob.obs.indicator, prob.obs.Fd])
    if prior_std is not None:
        fields.append(va_function("m_prior_std", prior_std))
    for method, (x_opt, u_opt) in results.items():
        fields += param_fields(method, x_opt, m_true) + [u_opt]
    best = "newtoncg" if "newtoncg" in results else next(iter(results))
    fields += param_fields("map", results[best][0], m_true)
    if len(results) == 2:
        fields += [va_function("m_diff_lbfgsb_minus_newtoncg", dm_methods),
                   va_function("C_diff_lbfgsb_minus_newtoncg", dC_methods)]
    if STYLE == "tissue":
        fields += [va_function("region", region_code(met.regions,
                                                     ["healthy", "border", "fibrosis"])),
                   va_function("fibrosis_fraction", met.frac_dof), geo.tissue]
    with XDMFFile(MPI.COMM_WORLD, str(case_dir / f"map_{case}.xdmf"), "w") as xf:
        xf.write_mesh(prob.domain)
        for fn in fields:
            xf.write_function(fn)

    with open(case_dir / f"metrics_{case}.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    plot_convergence(case_dir / f"convergence_{case}.png", case, hists)

    # --- console summary --------------------------------------------------------
    print(f"\n--- {case}: summary ---")
    print(f"  J(m_true) = {true_obj['J']:.4e}  (Phi={true_obj['Phi']:.3e}, "
          f"prior={true_obj['J_prior']:.3e})   J(m_init) = {init_obj['J']:.4e}")
    print(f"  {'metric':<16}" + "".join(f"{mm:>14}" for mm in args.methods))
    for key in ["J", "Phi", "J_prior", "proj_grad_inf", "n_iter", "n_forward",
                "n_hessvec", "wall_time_s", "C_rel_L2", "C_max_rel",
                "m_max_abs", "u_rel_L2", "F_rel_frob"]:
        print(f"  {key:<16}" + "".join(f"{metrics[mm][key]:>14.4e}" for mm in args.methods))
    for mm in args.methods:
        print(f"  {mm} stop: {metrics[mm]['stop_reason']}")
    mb = metrics[best]
    print("  mean C [kPa] MAP / true: "
          + "  ".join(f"{k} {mb[f'C_mean_est_{k}']:.2f}/{mb[f'C_mean_true_{k}']:.2f}"
                      for k in met.regions if f"C_mean_est_{k}" in mb))

# =============================================================================
# summary CSV
# =============================================================================

cols = ["case", "method", "stop_reason", "n_iter", "n_forward", "n_forward_failed",
        "n_hessvec", "wall_time_s",
        "J", "Phi", "J_prior", "proj_grad_inf",
        "C_rel_L2", "C_max_abs", "C_mean_abs", "C_max_rel", "C_mean_rel",
        "m_rel_L2", "m_max_abs", "m_mean_abs"] + \
       [f"C_mean_rel_{k}" for k in met.regions] + [f"C_rel_L2_{k}" for k in met.regions] + \
       ["u_rel_L2", "F_max_abs", "F_mean_abs", "F_rel_frob"]
with open(OUT / "summary.csv", "w") as f:
    f.write(",".join(cols) + "\n")
    for row in summary_rows:
        vals = [f'"{row.get(c, "")}"' if c == "stop_reason" else str(row.get(c, ""))
                for c in cols]
        f.write(",".join(vals) + "\n")

print(f"\nDone. Outputs in {OUT.resolve()}")
