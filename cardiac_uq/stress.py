"""Stress post-processing at the final load (patient meshes with tissue labels).

compute_stress(geo, F, J, P, I, output_dir) writes stress.xdmf (Cauchy stress,
von Mises, fibre stress, hydrostatic pressure, fibre stretch, cell-wise) and
stress_by_tissue.csv (healthy vs fibrosis, also without the basal 10%, where
the fixed base distorts the stress), and prints the table.
"""

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.io import XDMFFile

from cardiac_uq.lv_vtu import (MARKERS, cell_volumes, format_stats, region_stats,
                               write_stats_csv)


def _interpolation_points(V):
    ip = V.element.interpolation_points
    return ip() if callable(ip) else ip          # dolfinx 0.8 vs 0.9+


def _apicobasal_height(data):
    """Nodal height: 1 on the base plane, 0 at the apex (geometric)."""
    h = getattr(data, "height", None)
    if h is not None:
        return h
    pts = data.points
    bf = data.bnd_facets[data.bnd_markers == MARKERS["BASE"][0]]
    x = pts[bf]
    nb = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]).sum(axis=0)
    nb /= np.linalg.norm(nb)
    h = (pts - pts[np.unique(bf)].mean(axis=0)) @ nb
    h = h * np.sign(-h[np.argmax(np.abs(h))])      # apex at negative h
    return 1.0 + h / np.abs(h.min())


def compute_stress(geo, F, J, P, I, output_dir, base_cut=0.9):
    """
    Cauchy stress and scalar measures, cell-wise (DG0, evaluated at the
    cell midpoint), plus statistics per tissue region.

        sigma     = (1/J) P F^T                   Cauchy stress
        sigma_vm  = sqrt(3/2 dev(sigma):dev(sigma))   von Mises
        sigma_ff  = f . sigma f,  f = F f0/|F f0|      fibre stress
        p_hyd     = -tr(sigma)/3                  hydrostatic pressure
        lambda_f  = |F f0|                        fibre stretch

    Writes stress.xdmf and stress_by_tissue.csv, prints the table.
    """
    domain = geo.mesh
    comm = domain.comm
    Q0 = geo.tissue.function_space
    T0 = fem.functionspace(domain, ("DG", 0, (3, 3)))

    sigma = (1.0 / J) * P * F.T
    dev = sigma - ufl.tr(sigma) / 3.0 * I
    Ff0 = F * geo.f0
    lam_f = ufl.sqrt(ufl.inner(Ff0, Ff0))
    f_cur = Ff0 / lam_f

    exprs = {
        "sigma_vm": ufl.sqrt(1.5 * ufl.inner(dev, dev)),
        "sigma_ff": ufl.inner(sigma * f_cur, f_cur),
        "p_hyd":    -ufl.tr(sigma) / 3.0,
        "lambda_f": lam_f,
    }

    sig_fn = fem.Function(T0, name="sigma")
    sig_fn.interpolate(fem.Expression(sigma, _interpolation_points(T0)))

    funcs = {}
    for name, e in exprs.items():
        fn = fem.Function(Q0, name=name)
        fn.interpolate(fem.Expression(e, _interpolation_points(Q0)))
        fn.x.scatter_forward()
        funcs[name] = fn

    with XDMFFile(comm, str(output_dir / "stress.xdmf"), "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_function(sig_fn)
        for fn in funcs.values():
            xdmf.write_function(fn)
        xdmf.write_function(geo.tissue)

    # ---- statistics per region (owned cells, gathered on rank 0) ----------
    data = geo.data
    nloc = domain.topology.index_map(domain.topology.dim).size_local
    dofs = Q0.dofmap.list[:nloc, 0]
    cm = geo.cell_map[:nloc]

    local = {name: fn.x.array[dofs].copy() for name, fn in funcs.items()}
    local["_vol"] = cell_volumes(data.points, data.cells)[cm]
    local["_tissue"] = data.tissue[cm]
    local["_height"] = _apicobasal_height(data)[data.cells[cm]].mean(axis=1)

    gathered = comm.gather(local, root=0)
    rows = None
    if comm.rank == 0:
        allv = {k: np.concatenate([g[k] for g in gathered]) for k in local}
        fields = {k: v for k, v in allv.items() if not k.startswith("_")}
        rows = region_stats(fields, allv["_vol"], allv["_tissue"],
                            allv["_height"], base_cut=base_cut)
        write_stats_csv(rows, output_dir / "stress_by_tissue.csv")
        print("\nstress by tissue region (volume-weighted mean, "
              "ratio = mean / healthy mean)")
        print(format_stats(rows))
    return funcs, rows
