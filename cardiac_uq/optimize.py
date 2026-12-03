"""MAP optimizers on a MAPObjective, with bounds lo <= m <= hi.

    x, hist, info = run_lbfgsb(obj, x0, (lo, hi), gtol, ftol, maxiter)
    x, hist, info = run_newtoncg(obj, x0, (lo, hi), gtol, ftol, maxiter, cg_tol, cg_maxiter)

hist: one dict per outer iteration (iter, J, pgrad, n_forward, n_hessvec, cg_iters);
info: n_iter, n_forward, n_hessvec, wall_time_s, stop_reason, success.
Both reset the objective's counters first.
"""

import time

import numpy as np
from scipy.optimize import minimize

from cardiac_uq.newton_cg import inexact_newton_cg


def proj_grad_inf(x, g, bounds):
    """scipy L-BFGS-B's stopping measure: ||P(x - g) - x||_inf."""
    lo, hi = bounds
    return float(np.abs(np.clip(x - g, lo, hi) - x).max())


def run_lbfgsb(obj, x0, bounds, gtol, ftol, maxiter):
    lo, hi = bounds
    obj.reset()
    hist = []
    t0 = time.perf_counter()
    J0, g0 = obj.eval_J(x0), obj.eval_grad(x0)
    hist.append(dict(iter=0, J=J0, pgrad=proj_grad_inf(x0, g0, bounds),
                     n_forward=obj.n_forward, n_hessvec=0, cg_iters=0))

    # ------------------------------------------------------------------
    # Forward-failure guard (Newton-CG's line search has the equivalent).
    # A trial m from the line search can make the hyperelastic forward solve
    # diverge. Instead of crashing, return a large FINITE J (scipy's line
    # search mishandles inf/nan) with the last good gradient: the function
    # increase forces the line search to shrink the step.
    # ------------------------------------------------------------------
    last_good = {"J": J0, "g": g0.copy()}
    failed = {"x": None, "n": 0}

    def J_safe(x):
        if failed["x"] is not None and np.array_equal(x, failed["x"]):
            return 1e3 * (1.0 + abs(last_good["J"]))
        try:
            J_val = obj.eval_J(x)
        except RuntimeError as e:
            failed["x"], failed["n"] = x.copy(), failed["n"] + 1
            obj.x = None
            print(f"  [L-BFGS-B] forward solve failed at trial point ({e}); "
                  f"returning penalty so the line search backtracks")
            return 1e3 * (1.0 + abs(last_good["J"]))
        last_good["J"], last_good["g"] = J_val, obj.g.copy()
        return J_val

    def grad_safe(x):
        if failed["x"] is not None and np.array_equal(x, failed["x"]):
            return last_good["g"].copy()
        J_safe(x)   # (cache hit if already evaluated)
        if failed["x"] is not None and np.array_equal(x, failed["x"]):
            return last_good["g"].copy()
        return obj.eval_grad(x)

    def callback(intermediate_result):
        x = intermediate_result.x
        g = obj.eval_grad(x)
        hist.append(dict(iter=len(hist), J=float(intermediate_result.fun),
                         pgrad=proj_grad_inf(x, g, bounds), n_forward=obj.n_forward,
                         n_hessvec=0, cg_iters=0))
        print(f"  [L-BFGS-B] it {len(hist)-1:3d}  J={intermediate_result.fun:.6e}  "
              f"|Pg|inf={hist[-1]['pgrad']:.3e}  fwd={obj.n_forward}")

    res = minimize(J_safe, x0.copy(), jac=grad_safe, method="L-BFGS-B",
                   bounds=[(lo, hi)] * len(x0), callback=callback,
                   options={"ftol": ftol, "gtol": gtol, "maxiter": maxiter, "disp": False})
    wall = time.perf_counter() - t0
    info = dict(n_iter=int(res.nit), n_forward=obj.n_forward, n_hessvec=0,
                n_forward_failed=failed["n"],
                wall_time_s=wall, stop_reason=str(res.message), success=bool(res.success))
    return res.x.copy(), hist, info


def run_newtoncg(obj, x0, bounds, gtol, ftol, maxiter, cg_tol=0.1, cg_maxiter=200,
                 verbose=False):
    obj.reset()
    snapshots = []   # eval_grad is called once at the top of every outer iteration

    def grad_logged(x):
        g = obj.eval_grad(x)
        snapshots.append((obj.n_forward, obj.n_hessvec, proj_grad_inf(x, g, bounds)))
        return g

    t0 = time.perf_counter()
    x_opt, nhist = inexact_newton_cg(
        obj.eval_J, grad_logged, obj.build_hop, x0=x0.copy(),
        max_outer_iter=maxiter, grad_tol=gtol, ftol=ftol,
        cg_tol=cg_tol, cg_maxiter=cg_maxiter,
        bounds=bounds, eisenstat_walker=True, verbose=verbose)
    wall = time.perf_counter() - t0

    hist = [dict(iter=h["iter"], J=h["J"], pgrad=pg, n_forward=nf, n_hessvec=nh,
                 cg_iters=h["cg_iters"]) for h, (nf, nh, pg) in zip(nhist, snapshots)]
    stop = nhist[-1].get("stopped_reason", "max_outer_iter") if nhist else "none"
    n_steps = sum(1 for h in nhist if "stopped_reason" not in h)
    info = dict(n_iter=n_steps, n_forward=obj.n_forward, n_hessvec=obj.n_hessvec,
                wall_time_s=wall, stop_reason=stop, success=stop in ("gtol", "ftol"))
    return x_opt, hist, info


def save_history(path, hist):
    np.savetxt(path, np.array([[h["iter"], h["J"], h["pgrad"], h["n_forward"],
                                h["n_hessvec"], h["cg_iters"]] for h in hist]),
               header="iter J proj_grad_inf n_forward n_hessvec cg_iters")
