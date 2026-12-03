"""Synthetic ("true") stiffness fields C [kPa] used to generate the data.

    C = true_stiffness(geo, "linear")                  # Case 1: 2 -> 3 kPa along x
    C = true_stiffness(geo, "inclusion")               # Case 2: stiff sphere (6 kPa in 2 kPa)
    C = true_stiffness(geo, "tissue", space="DG0")     # Case 3: from the fibrosis labels

"linear" and "inclusion" work on any mesh (P1 interpolation); "tissue" needs a
geometry read from a .vtu (geo.data with the cell labels), and gives
c_healthy in healthy tissue and c_healthy * fibrosis_factor in the fibrosis
labels, either cell-wise (DG0, sharp border) or as the nodal average of the
cell values (P1, smooth border).

"fibrosis" is accepted as the old name of "inclusion" (ellipsoid Case 2).
"""

import numpy as np
from dolfinx import fem

CASES = ("linear", "inclusion", "tissue")
ALIASES = {"fibrosis": "inclusion"}


def linear_field(x):
    """2 kPa at the smallest x, 3 kPa at the largest (over the points given)."""
    xx = x[0]
    return 2.0 + (xx - xx.min()) / (xx.max() - xx.min())


def inclusion_field(x, centre=(-5, -2, -9), r0=5.0, r1=10.0, c_centre=6.0, c_far=2.0):
    """c_centre inside radius r0, c_far outside r1, smoothstep in between."""
    xc, yc, zc = centre
    dx = x[0] - xc
    dy = x[1] - yc
    dz = x[2] - zc
    r = np.sqrt(dx * dx + dy * dy + dz * dz)

    def smoothstep(t):
        return 3 * t * t - 2 * t * t * t

    C = np.zeros_like(r)
    inside = r <= r0
    outside = r >= r1
    middle = (~inside) & (~outside)
    C[inside] = c_centre
    C[outside] = c_far
    t = (r1 - r[middle]) / (r1 - r0)
    C[middle] = c_far + (c_centre - c_far) * smoothstep(t)
    return C


def tissue_field(geo, c_healthy=2.0, fibrosis_factor=3.0, space="DG0"):
    """C from the .vtu tissue labels, cell-wise (DG0) or nodal average (P1)."""
    from scipy.spatial import cKDTree
    from cardiac_uq.lv_vtu import stiffness_per_cell

    if geo.data is None:
        raise ValueError("truth 'tissue' needs a geometry read from a .vtu with tissue labels")
    domain, data = geo.mesh, geo.data
    C_cells = stiffness_per_cell(data.tissue, c_healthy, fibrosis_factor)

    if space == "DG0":
        Va = fem.functionspace(domain, ("DG", 0))
        CC = fem.Function(Va, name="C")
        CC.x.array[Va.dofmap.list[:geo.ncells, 0]] = C_cells[geo.cell_map]
    elif space == "P1":
        npts = len(data.points)
        vsum = np.bincount(data.cells.ravel(), weights=np.repeat(C_cells, 4), minlength=npts)
        vcnt = np.bincount(data.cells.ravel(), minlength=npts)
        C_nodes = vsum / np.maximum(vcnt, 1)

        Va = fem.functionspace(domain, ("Lagrange", 1))
        CC = fem.Function(Va, name="C")
        coords = Va.tabulate_dof_coordinates()[:, :3]
        dist, k = cKDTree(data.points).query(coords)
        assert dist.max() < 1e-6 * np.ptp(data.points, axis=0).max()
        CC.x.array[:] = C_nodes[k]
    else:
        raise ValueError("space must be 'DG0' or 'P1'")

    CC.x.scatter_forward()
    return CC


def true_stiffness(geo, case, space="P1", c_healthy=2.0, fibrosis_factor=3.0):
    """The true C as a dolfinx Function (P1, or DG0 for 'tissue' if asked)."""
    case = ALIASES.get(case, case)
    if case == "tissue":
        return tissue_field(geo, c_healthy, fibrosis_factor, space=space)
    if case not in CASES:
        raise ValueError(f"unknown truth {case!r}; use one of {CASES} (or 'fibrosis')")
    if space != "P1":
        raise ValueError(f"truth {case!r} is defined in P1 only")
    Va = fem.functionspace(geo.mesh, ("Lagrange", 1))
    CC = fem.Function(Va, name="C")
    CC.interpolate(linear_field if case == "linear" else inclusion_field)
    return CC
