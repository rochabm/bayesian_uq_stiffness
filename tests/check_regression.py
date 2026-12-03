"""
check_regression.py
-------------------
Compares the outputs in results/ with the frozen outputs of paper-v1 in
reference/ (same folder layout). Nothing is run: produce the results first
(full runs, or a subset), then check.

    python -m tests.check_regression                         # everything found in reference/
    python -m tests.check_regression --only ellipsoid/uq     # one part (glob on the path)
    python -m tests.check_regression --only verification priors -v

What is compared (files present in reference/; a reference file without a
result is MISSING, which fails unless --allow-missing):

    calib_summary.txt        calibrated gamma, delta, targets, measured std / rho
    taylor_remainders*.txt   R_grad, R_hess and their convergence rates
    m_map*.npy               MAP point, max |dm|
    eigenvalues*.txt         eigenvalues > 1 and their number
    *.json                   recursively, key by key, with the rules below

Rules for JSON values:
    settings                 must be identical (except paths) -> otherwise the run
                             used other options and the comparison is meaningless
    iteration counts         outer iterations and forward solves exact (one more
                             or less only WARN; forward solves with the same number
                             of outer iterations only WARN), except
                             L-BFGS-B and Case 3 (loose, +-15 %); Hessian products
                             and CG steps loose everywhere: all depend on round-off
                             near a stopping tolerance
    stop reason, gradient    only WARN if different (round-off near the optimum)
    times, paths             ignored
    other numbers            relative tolerance (--rtol, default 1e-4; 1e-3 for Case 3)

Exit code 1 if any check FAILs.
"""

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np

IGNORE_KEYS = {"output_dir", "map_from", "source", "vtu", "fiber_vtu", "root", "mesh",
               "verbose_forward", "stress", "show"}
COUNT_KEYS = {"n_iter", "n_forward", "n_hessvec", "n_hessian_applies", "n_forward_failed",
              "cg_iters", "nit", "nfev"}
# inner CG counts: CG stops at a tolerance (Eisenstat-Walker), and round-off of
# multithreaded BLAS / MUMPS decides whether one more step is taken -> loose everywhere
INNER_COUNT_KEYS = {"n_hessvec", "n_hessian_applies", "cg_iters"}
WARN_KEYS = {"stop_reason", "proj_grad_inf", "grad_inf", "residuals", "success",
             "n_negative_clipped", "n_negative_variance_clipped"}
LOOSE_PATHS = ("lbfgsb", "lv_patient", "patient")   # run-to-run variation of the stop

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


class Report:
    def __init__(self, verbose):
        self.verbose = verbose
        self.rows = []

    def add(self, status, where, msg):
        self.rows.append((status, where, msg))
        if status != PASS or self.verbose:
            print(f"  {status:4s}  {where}: {msg}")

    def count(self, status):
        return sum(1 for s, _, _ in self.rows if s == status)


# =============================================================================
# helpers
# =============================================================================

def close(a, b, rtol, atol=1e-12):
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def roughly_equal(a, b, rtol=0.5):
    """For values that only WARN: numbers (also in lists) within rtol, others equal."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return close(float(a), float(b), rtol)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(roughly_equal(x, y, rtol) for x, y in zip(a, b))
    return a == b


def is_loose(path):
    return any(t in str(path) for t in LOOSE_PATHS)


def rtol_for(path, rtol):
    return max(rtol, 1e-3) if is_loose(path) else rtol


# =============================================================================
# JSON
# =============================================================================

def compare_json(ref, res, where, rep, rtol, keypath=""):
    if isinstance(ref, dict):
        if not isinstance(res, dict):
            rep.add(FAIL, where, f"{keypath}: dict expected")
            return
        for k, v in ref.items():
            kp = f"{keypath}.{k}" if keypath else k
            if k in IGNORE_KEYS or "time" in k:
                continue
            if k not in res:
                rep.add(FAIL, where, f"{kp}: missing in result")
                continue
            if k == "settings" or keypath.endswith("settings"):
                compare_settings(v, res[k], where, rep, kp)
            elif (k == "n_forward" and "n_iter" in ref and ref["n_iter"] == res.get("n_iter")
                  and v != res[k]):
                # same number of outer steps: the extra forward solves are line-search
                # evaluations (e.g. a final line search that used all its backtracks
                # at round-off level) -> WARN
                rep.add(WARN, where, f"{kp}: {v} -> {res[k]} (same n_iter = {ref['n_iter']}: "
                                     "line-search evaluations)")
            else:
                compare_json(v, res[k], where, rep, rtol, kp)
        return

    key = keypath.rsplit(".", 1)[-1]
    if key in WARN_KEYS:
        if not roughly_equal(ref, res):
            rep.add(WARN, where, f"{keypath}: {ref} -> {res}")
        return

    if isinstance(ref, list):
        if not isinstance(res, list) or len(ref) != len(res):
            rep.add(FAIL, where, f"{keypath}: list length {len(ref)} -> "
                                 f"{len(res) if isinstance(res, list) else type(res).__name__}")
            return
        for i, (a, b) in enumerate(zip(ref, res)):
            compare_json(a, b, where, rep, rtol, f"{keypath}[{i}]")
        return

    if isinstance(ref, bool) or isinstance(ref, str) or ref is None:
        if ref != res:
            rep.add(FAIL, where, f"{keypath}: {ref!r} -> {res!r}")
        return

    if isinstance(ref, (int, float)):
        if not isinstance(res, (int, float)):
            rep.add(FAIL, where, f"{keypath}: number expected, got {res!r}")
            return
        if key in COUNT_KEYS:
            if is_loose(where) or key in INNER_COUNT_KEYS:
                ok = abs(res - ref) <= max(2, 0.15 * abs(ref))
                status = PASS if res == ref else (WARN if ok else FAIL)
            else:
                # one step more or less: the last step crossed the stopping tolerance
                # in one run and not in the other (also changes stop_reason) -> WARN
                status = PASS if res == ref else (WARN if abs(res - ref) <= 1 else FAIL)
            if status != PASS:
                rep.add(status, where, f"{keypath}: {ref} -> {res}")
            return
        if not close(float(ref), float(res), rtol_for(where, rtol)):
            rep.add(FAIL, where, f"{keypath}: {ref:.6g} -> {res:.6g} "
                                 f"(rel {abs(res - ref) / max(abs(ref), 1e-300):.1e})")


def compare_settings(ref, res, where, rep, keypath):
    if not isinstance(ref, dict) or not isinstance(res, dict):
        if ref != res:
            rep.add(FAIL, where, f"{keypath}: {ref!r} -> {res!r}")
        return
    diffs = []
    for k, v in ref.items():
        if k in IGNORE_KEYS or "time" in k:
            continue
        if k not in res:
            diffs.append(f"{k} missing")
        elif isinstance(v, float) and isinstance(res[k], (int, float)):
            if not close(v, float(res[k]), 1e-9):
                diffs.append(f"{k}: {v} -> {res[k]}")
        elif v != res[k]:
            diffs.append(f"{k}: {v!r} -> {res[k]!r}")
    if diffs:
        rep.add(FAIL, where, f"{keypath} differ (run with other options?): " + "; ".join(diffs))


# =============================================================================
# text / npy formats
# =============================================================================

def compare_calib(ref_f, res_f, where, rep, rtol):
    def parse(f):
        out = {}
        for line in Path(f).read_text().splitlines():
            parts = line.split("#")[0].split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = [float(x) for x in parts[1:]]
                except ValueError:
                    out[parts[0]] = parts[1:]
        return out
    a, b = parse(ref_f), parse(res_f)
    for k, v in a.items():
        if k in IGNORE_KEYS:
            continue
        if k not in b:
            rep.add(FAIL, where, f"{k}: missing in result")
        elif isinstance(v[0], float):
            for x, y in zip(v, b[k]):
                if not close(x, y, rtol):
                    rep.add(FAIL, where, f"{k}: {x:.6g} -> {y:.6g}")
        elif v != b[k]:
            rep.add(FAIL, where, f"{k}: {v} -> {b[k]}")


def rates(eps, R):
    return np.log(R[1:] / R[:-1]) / np.log(eps[1:] / eps[:-1])


def compare_taylor(ref_f, res_f, where, rep, rtol):
    a, b = np.loadtxt(ref_f, ndmin=2), np.loadtxt(res_f, ndmin=2)
    if a.shape != b.shape or not np.allclose(a[:, 0], b[:, 0]):
        rep.add(FAIL, where, "different eps values")
        return
    eps = a[:, 0]
    for j, name, p in [(1, "R_grad", 2), (2, "R_hess", 3)]:
        ra, rb = rates(eps, a[:, j]), rates(eps, b[:, j])
        n = max(len(ra) - 2, len(ra) // 2)                 # average as the test scripts
        ma, mb = np.nanmean(ra[:n]), np.nanmean(rb[:n])
        if abs(mb - p) > 0.1:
            rep.add(FAIL, where, f"{name} average rate {mb:.3f} (expected {p})")
        elif abs(mb - ma) > 0.02:
            rep.add(WARN, where, f"{name} average rate {ma:.3f} -> {mb:.3f}")
        rel = np.abs(b[:, j] - a[:, j]) / np.maximum(np.abs(a[:, j]), 1e-300)
        if j == 1 and rel.max() > max(rtol, 1e-3):
            rep.add(FAIL, where, f"R_grad differs by up to {rel.max():.1e} (relative)")


def compare_mmap(ref_f, res_f, where, rep, tol):
    a, b = np.load(ref_f), np.load(res_f)
    if a.shape != b.shape:
        rep.add(FAIL, where, f"shape {a.shape} -> {b.shape}")
        return
    d = float(np.abs(a - b).max())
    tol = tol * 100 if is_loose(where) else tol
    if d > tol:
        rep.add(FAIL, where, f"max |dm| = {d:.2e} > {tol:.0e}")
    else:
        rep.add(PASS, where, f"max |dm| = {d:.2e}")


def compare_eig(ref_f, res_f, where, rep, rtol):
    a, b = np.loadtxt(ref_f), np.loadtxt(res_f)
    na, nb = int(np.sum(a > 1)), int(np.sum(b > 1))
    if abs(na - nb) > max(1, 0.01 * na):
        rep.add(FAIL, where, f"# eigenvalues > 1: {na} -> {nb}")
    elif na != nb:
        rep.add(WARN, where, f"# eigenvalues > 1: {na} -> {nb}")
    k = min(na, nb, len(a), len(b))
    if k:
        rel = np.abs(b[:k] - a[:k]) / a[:k]
        tol = max(rtol, 1e-3) * (10 if is_loose(where) else 1)
        if rel.max() > tol:
            rep.add(FAIL, where, f"eigenvalues > 1 differ by up to {rel.max():.1e} (relative)")


# =============================================================================
# main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default="reference")
    ap.add_argument("--results", default="results")
    ap.add_argument("--only", nargs="+", default=None, metavar="PATTERN",
                    help="Only reference files whose path contains one of these (glob)")
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--mmap-tol", type=float, default=1e-5,
                    help="Max |dm| of the MAP point (x100 for L-BFGS-B / Case 3)")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true", help="Also list passing checks")
    a = ap.parse_args()

    ref_root, res_root = Path(a.reference), Path(a.results)
    if not ref_root.is_dir():
        sys.exit(f"reference folder '{ref_root}' not found")
    files = sorted(p for p in ref_root.rglob("*") if p.is_file())
    if a.only:
        files = [p for p in files
                 if any(fnmatch.fnmatch(str(p.relative_to(ref_root)), f"*{pat}*")
                        for pat in a.only)]
    if not files:
        sys.exit("no reference files selected")

    rep = Report(a.verbose)
    n_checked = 0
    for ref_f in files:
        rel = ref_f.relative_to(ref_root)
        res_f = res_root / rel
        where = str(rel)
        name = ref_f.name
        if name.endswith((".tex", ".log", ".png", ".pdf")):
            continue
        if not res_f.exists():
            rep.add(WARN if a.allow_missing else FAIL, where, "MISSING in results")
            continue
        n_before = len(rep.rows)
        try:
            if name == "calib_summary.txt":
                compare_calib(ref_f, res_f, where, rep, 1e-6)
            elif name.startswith("taylor_remainders"):
                compare_taylor(ref_f, res_f, where, rep, a.rtol)
            elif name.startswith("m_map") and name.endswith(".npy"):
                compare_mmap(ref_f, res_f, where, rep, a.mmap_tol)
            elif name.startswith("eigenvalues") and name.endswith(".txt"):
                compare_eig(ref_f, res_f, where, rep, a.rtol)
            elif name.endswith(".json"):
                compare_json(json.load(open(ref_f)), json.load(open(res_f)), where, rep, a.rtol)
            else:
                continue
        except Exception as err:                     # unreadable / unexpected format
            rep.add(FAIL, where, f"could not compare ({err})")
        n_checked += 1
        if len(rep.rows) == n_before:
            rep.add(PASS, where, "identical within tolerance")

    nf, nw = rep.count(FAIL), rep.count(WARN)
    print(f"\n{n_checked} files compared: {nf} FAIL, {nw} WARN")
    print("RESULT:", "FAILED" if nf else ("PASSED (with warnings)" if nw else "PASSED"))
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
