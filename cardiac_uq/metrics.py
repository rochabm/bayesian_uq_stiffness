"""Error metrics of a MAP estimate against the truth, and the regions they use.

Two definitions are kept, as in the paper (metrics_style(geo) picks one):

  style "sphere" (ellipsoid, Tables 3-4): regions core / transition / healthy by the
      distance to the centre of the Case 2 inclusion; C_rel_L2 with the consistent
      mass matrix; per region the plain nodal means C_mean_rel/est/true_<region>.
  style "tissue" (.vtu meshes, Table 5): regions fibrosis / border / healthy from the
      tissue labels; C_rel_L2 with the lumped mass; per region C_rel_L2_<region> and
      lumped-mass weighted means C_mean_est/true_<region>.

Every other metric is computed the same way for both, so a style only adds keys.

    met = Metrics(prob, style)       # prob from cardiac_uq.inverse.build_problem
    met.param(m_est, m_true), met.state(u_est, u_true, Fd_clean)
"""

import numpy as np
import ufl
from dolfinx import fem

from cardiac_uq.utils import compute_Fh

INCLUSION = dict(centre=(-5.0, -2.0, -9.0), r0=5.0, r1=10.0)     # Case 2, cardiac_uq.truth


def metrics_style(geo):
    """'tissue' for meshes with fibrosis labels (Case 3), else 'sphere' (Cases 1-2,
    also the ellipsoid written as a .vtu without labels)."""
    from cardiac_uq.lv_vtu import FIBROSIS_LABELS
    if geo.data is not None and np.isin(geo.data.tissue, FIBROSIS_LABELS).any():
        return "tissue"
    return "sphere"


def sphere_regions(Va, centre=INCLUSION["centre"], r0=INCLUSION["r0"], r1=INCLUSION["r1"]):
    """core (r <= r0), transition, healthy (r >= r1) on the P1 dofs."""
    r = np.linalg.norm(Va.tabulate_dof_coordinates() - np.array(centre), axis=1)
    return {"core": r <= r0, "transition": (r > r0) & (r < r1), "healthy": r >= r1}


def tissue_regions(geo, Va):
    """fibrosis (all cells fibrotic) / border / healthy on the P1 dofs, from the .vtu labels.

    Returns (regions, fibrotic fraction per dof, fibrosis info dict)."""
    from scipy.spatial import cKDTree
    from cardiac_uq.lv_vtu import FIBROSIS_LABELS, cell_volumes

    data = geo.data
    is_fib = np.isin(data.tissue, FIBROSIS_LABELS).astype(float)
    npts = len(data.points)
    frac_fib = (np.bincount(data.cells.ravel(), weights=np.repeat(is_fib, 4), minlength=npts)
                / np.maximum(np.bincount(data.cells.ravel(), minlength=npts), 1))
    dof_xyz = Va.tabulate_dof_coordinates()[:, :3]
    dist, k_pt = cKDTree(data.points).query(dof_xyz)
    assert dist.max() < 1e-6 * np.ptp(data.points, axis=0).max(), "dof/vtu node matching failed"
    frac_dof = frac_fib[k_pt]
    regions = {"fibrosis": frac_dof >= 1.0 - 1e-12,
               "border": (frac_dof > 1e-12) & (frac_dof < 1.0 - 1e-12),
               "healthy": frac_dof <= 1e-12}
    vols = cell_volumes(data.points, data.cells)
    V_fib = float(vols[is_fib > 0].sum())
    info = dict(n_cells_fibrosis=int(is_fib.sum()), fibrosis_volume=V_fib,
                fibrosis_fraction=V_fib / float(vols.sum()),
                fibrosis_equiv_radius=(3.0 * V_fib / (4.0 * np.pi)) ** (1.0 / 3.0))
    return regions, frac_dof, info


def region_code(regions, order=None):
    """0, 1, 2, ... per dof, in `order` (default: the order of the regions dict).
    The patient outputs use healthy 0, border 1, fibrosis 2."""
    order = list(regions) if order is None else order
    code = np.zeros(len(next(iter(regions.values()))))
    for i, name in enumerate(order):
        code[regions[name]] = i
    return code


class Metrics:
    def __init__(self, prob, style):
        if style not in ("sphere", "tissue"):
            raise ValueError(f"unknown metrics style {style!r}")
        self.prob, self.style = prob, style
        V, Va, dx = prob.V, prob.Va, prob.model.dx
        self.lo, self.hi = prob.bounds
        self._err, self._ref = fem.Function(Va), fem.Function(Va)
        self._l2_err = fem.form(self._err ** 2 * dx)
        self._l2_ref = fem.form(self._ref ** 2 * dx)
        self._uerr, self._uref = fem.Function(V), fem.Function(V)
        self._l2_uerr = fem.form(ufl.inner(self._uerr, self._uerr) * dx)
        self._l2_uref = fem.form(ufl.inner(self._uref, self._uref) * dx)
        self.tissue_info = None
        self.frac_dof = None
        if style == "sphere":
            self.regions = sphere_regions(Va)
        else:
            self.regions, self.frac_dof, self.tissue_info = tissue_regions(prob.geo, Va)

    def _l2(self, err, ref):
        self._err.x.array[:] = err
        self._ref.x.array[:] = ref
        return (np.sqrt(fem.assemble_scalar(self._l2_err)),
                np.sqrt(fem.assemble_scalar(self._l2_ref)))

    def _l2_lumped(self, err, ref, mask=None):
        w = self.prob.prior.M_lump if mask is None else self.prob.prior.M_lump * mask
        return float(np.sqrt(np.sum(w * err ** 2) / max(np.sum(w * ref ** 2), 1e-300)))

    def param(self, m_est, m_true):
        """Errors in C = exp(m) (kPa) and in m = log C."""
        C_est, C_true = np.exp(m_est), np.exp(m_true)
        out = {}
        l2e, l2r = self._l2(C_est - C_true, C_true)
        abs_C = np.abs(C_est - C_true)
        rel_C = abs_C / C_true
        out.update(C_rel_L2=float(l2e / l2r), C_abs_L2=float(l2e),
                   C_max_abs=float(abs_C.max()), C_mean_abs=float(abs_C.mean()),
                   C_max_rel=float(rel_C.max()), C_mean_rel=float(rel_C.mean()))
        l2e_m, l2r_m = self._l2(m_est - m_true, m_true)
        abs_m = np.abs(m_est - m_true)
        out.update(m_rel_L2=float(l2e_m / max(l2r_m, 1e-30)), m_abs_L2=float(l2e_m),
                   m_max_abs=float(abs_m.max()), m_mean_abs=float(abs_m.mean()))
        # active bounds: if > 0 the MAP is a constrained minimizer, not a
        # stationary point of J (matters for the Laplace approximation)
        tol_b = 1e-10
        out.update(n_at_lower_bound=int(np.sum(m_est <= self.lo + tol_b)),
                   n_at_upper_bound=int(np.sum(m_est >= self.hi - tol_b)))
        if self.style == "sphere":
            for name, mask in self.regions.items():
                if mask.any():
                    out[f"C_mean_rel_{name}"] = float(rel_C[mask].mean())
                    out[f"C_mean_est_{name}"] = float(C_est[mask].mean())
                    out[f"C_mean_true_{name}"] = float(C_true[mask].mean())
        else:
            dC = C_est - C_true
            out["C_rel_L2"] = self._l2_lumped(dC, C_true)          # Table 5 definition
            M = self.prob.prior.M_lump
            for name, mask in self.regions.items():
                if mask.any():
                    w = M[mask]
                    out[f"C_rel_L2_{name}"] = self._l2_lumped(dC, C_true, mask.astype(float))
                    out[f"C_mean_est_{name}"] = float(w @ C_est[mask] / w.sum())
                    out[f"C_mean_true_{name}"] = float(w @ C_true[mask] / w.sum())
        return out

    def state(self, u_est, u_true, Fd_ref):
        self._uerr.x.array[:] = u_est.x.array - u_true.x.array
        self._uref.x.array[:] = u_true.x.array
        u_rel = np.sqrt(fem.assemble_scalar(self._l2_uerr) / fem.assemble_scalar(self._l2_uref))
        du = u_est.x.array - u_true.x.array
        u_rel_nodal = np.linalg.norm(du) / max(np.linalg.norm(u_true.x.array), 1e-300)
        eF = compute_Fh(self.prob.domain, u_est, self.prob.dofs) - Fd_ref
        return dict(u_rel_L2=float(u_rel), u_rel_nodal=float(u_rel_nodal),
                    F_max_abs=float(np.abs(eF).max()), F_mean_abs=float(np.abs(eF).mean()),
                    F_rel_frob=float(np.linalg.norm(eF) / np.linalg.norm(Fd_ref)))
