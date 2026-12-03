"""
make_lv_ellipsoid_vtu.py
------------------------
Writes the ellipsoid LV of Cases 1-2 (cardiac-geometriesx, as in the paper runs)
as a .vtu with the same structure as lv_patient_7_tissue.vtu, so that it can be
used like a patient mesh:

    tetrahedra
    cell field "tissue"          0 everywhere (healthy); with --label-inclusion the
                                 cells inside the Case 2 core (r <= 5 mm) get label 1
    cell fields "f_0","s_0","n_0" the DG0 fibres of cardiac-geometriesx (+40/-50 deg),
                                 read back with --fiber-vtu <same file>

It also checks that the boundary markers the .vtu reader computes from the surface
(cardiac_uq.lv_vtu: base = largest flat facet set, endo = smaller closed piece)
agree with the cardiac-geometriesx facet tags (5 base, 6 endo, 7 epi).

    python -m tools.make_lv_ellipsoid_vtu                       # -> data/lv_ellipsoid.vtu
    python -m tools.make_lv_ellipsoid_vtu --label-inclusion --out data/lv_ellipsoid_inclusion.vtu

Then, e.g.:
    python -m drivers.map --mesh data/lv_ellipsoid.vtu --fiber-vtu data/lv_ellipsoid.vtu \\
        --config configs/map_ellipsoid.json --cases fibrosis --methods newtoncg
"""

import argparse
from pathlib import Path

import numpy as np
import meshio
from scipy.spatial import cKDTree

import dolfinx.mesh
from cardiac_uq.geometry import load_geometry
from cardiac_uq.lv_vtu import boundary_facets, classify_boundary
from cardiac_uq.metrics import INCLUSION


def dg0_cell_values(fn, ncells):
    """(ncells, 3) values of a DG0 vector function, in cell order."""
    V = fn.function_space
    blocks = V.dofmap.list[:ncells, 0]
    return fn.x.array.reshape(-1, V.dofmap.bs)[blocks].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", default="data/lv_ellipsoid.vtu")
    ap.add_argument("--geodir", default="lv_ellipsoid", help="cardiac-geometriesx folder")
    ap.add_argument("--label-inclusion", action="store_true",
                    help="tissue = 1 in the cells inside the Case 2 core (r <= r0)")
    a = ap.parse_args()

    geo = load_geometry("ellipsoid", geodir=a.geodir)
    domain = geo.mesh
    tdim = domain.topology.dim
    ncells = domain.topology.index_map(tdim).size_local
    pts = domain.geometry.x[:, :3].copy()
    cells = np.asarray(domain.geometry.dofmap, dtype=np.int64)[:ncells]

    f0, s0, n0 = (dg0_cell_values(f, ncells) for f in (geo.f0, geo.s0, geo.n0))
    tissue = np.zeros(ncells)
    if a.label_inclusion:
        r = np.linalg.norm(pts[cells].mean(axis=1) - np.array(INCLUSION["centre"]), axis=1)
        tissue[r <= INCLUSION["r0"]] = 1.0
    norms = np.linalg.norm(f0, axis=1)
    print(f"{len(pts)} nodes, {ncells} tets; |f0| in [{norms.min():.6f}, {norms.max():.6f}]; "
          f"{int(tissue.sum())} cells labelled fibrosis")

    # ---- boundary markers: .vtu reader vs cardiac-geometriesx ---------------
    facets = boundary_facets(cells)
    markers = classify_boundary(pts, facets)
    domain.topology.create_connectivity(tdim - 1, tdim)
    ffun = geo.ffun
    keep = np.isin(ffun.values, (5, 6, 7))
    fidx = ffun.indices[keep]
    fnodes = dolfinx.mesh.entities_to_geometry(domain, tdim - 1, fidx, False)
    dist, j = cKDTree(pts[facets].mean(axis=1)).query(pts[fnodes].mean(axis=1))
    assert dist.max() < 1e-8, "facet matching failed"
    ref, got = ffun.values[keep], markers[j]
    for m, name in ((5, "base"), (6, "endo"), (7, "epi")):
        sel = ref == m
        print(f"  {name}: {int(sel.sum())} facets, {int((got[sel] == m).sum())} with the same "
              f"marker in the .vtu reader")
    n_bad = int((ref != got).sum())
    print("  boundary markers: " + ("identical" if n_bad == 0 else
                                    f"{n_bad} of {len(ref)} facets differ"))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(out, meshio.Mesh(
        points=pts, cells=[("tetra", cells)],
        cell_data={"tissue": [tissue], "f_0": [f0], "s_0": [s0], "n_0": [n0]}))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
