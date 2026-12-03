"""LV geometries: the idealized ellipsoid (Cases 1-2) or a patient mesh from a .vtu.

    geo = load_geometry("ellipsoid")                       # cardiac_geometries
    geo = load_geometry("data/lv_patient_7_tissue.vtu")    # any LV .vtu with "tissue"

Both return the same kind of object, with

    mesh, ffun (facet tags), markers, base_marker, endo_marker,
    f0, s0, n0 (fibre, sheet, sheet-normal fields), kind ("ellipsoid" | "vtu"),
    tissue (DG0 labels; None for the ellipsoid),
    data, cell_map, ncells (the .vtu arrays and the dolfinx -> .vtu cell map; None
    for the ellipsoid),

so the forward and inverse code does not need to know which one it got.
Facet markers: 5 = base (fixed), 6 = endocardium (pressure), 7 = epicardium.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI
from dolfinx import default_scalar_type, fem

BASE_MARKER, ENDO_MARKER = 5, 6
FIBER_ANGLES = dict(alpha_endo=40.0, alpha_epi=-50.0)    # helix angles [deg]


def load_geometry(spec="ellipsoid", *, fiber_vtu=None, geodir="lv_ellipsoid", psize_ref=3,
                  comm=MPI.COMM_WORLD, verbose=True):
    """spec = "ellipsoid" or the path of an LV .vtu (with the cell field "tissue").

    ellipsoid: read from `geodir` if it holds a saved geometry, else generated there
               (psize_ref = 3, DG0 fibres, +40/-50 degrees).
    .vtu     : rule-based fibres (+40/-50 degrees), or copied from fiber_vtu.
    """
    if str(spec) == "ellipsoid":
        return load_ellipsoid(geodir, psize_ref=psize_ref, comm=comm, verbose=verbose)
    return load_vtu_geometry(spec, fiber_vtu=fiber_vtu, comm=comm)


def _wrap(mesh, ffun, markers, f0, s0, n0, kind, tissue=None, data=None, cell_map=None,
          ncells=None):
    base, endo = markers["BASE"][0], markers["ENDO"][0]
    if (base, endo) != (BASE_MARKER, ENDO_MARKER):
        raise RuntimeError(f"unexpected facet markers {markers}: the code assumes base = "
                           f"{BASE_MARKER}, endocardium = {ENDO_MARKER}")
    return SimpleNamespace(mesh=mesh, ffun=ffun, markers=markers, base_marker=base,
                           endo_marker=endo, f0=f0, s0=s0, n0=n0, kind=kind, tissue=tissue,
                           data=data, cell_map=cell_map, ncells=ncells)


# -----------------------------------------------------------------------------
# idealized ellipsoid (cardiac_geometries)
# -----------------------------------------------------------------------------

def load_ellipsoid(geodir="lv_ellipsoid", psize_ref=3, comm=MPI.COMM_WORLD, verbose=True):
    import cardiac_geometries
    geodir = Path(geodir)
    try:
        try:
            g = cardiac_geometries.geometry.Geometry.from_folder(geodir)
        except TypeError:                     # newer cardiac_geometries: (comm, folder)
            g = cardiac_geometries.geometry.Geometry.from_folder(comm, geodir)
        if verbose:
            print(f"Loaded geometry from {geodir}")
    except Exception:
        g = cardiac_geometries.mesh.lv_ellipsoid(
            outdir=geodir, create_fibers=True, fiber_space="DG_0",
            psize_ref=psize_ref, r_short_epi=10,
            fiber_angle_endo=FIBER_ANGLES["alpha_endo"],
            fiber_angle_epi=FIBER_ANGLES["alpha_epi"])
        if verbose:
            print(f"Generated new geometry in {geodir}")
    return _wrap(g.mesh, g.ffun, g.markers, g.f0, g.s0, g.n0, kind="ellipsoid")


# -----------------------------------------------------------------------------
# patient mesh from a .vtu
# -----------------------------------------------------------------------------

def _create_mesh(comm, cells, x):
    import basix.ufl
    import dolfinx.mesh
    import ufl
    coord_el = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    ufl_domain = ufl.Mesh(coord_el)
    try:                                   # dolfinx 0.8 / 0.9
        return dolfinx.mesh.create_mesh(comm, cells, x, ufl_domain)
    except TypeError:                      # dolfinx >= 0.10 argument order
        return dolfinx.mesh.create_mesh(comm, cells, ufl_domain, x)


def load_vtu_geometry(vtu_path, fiber_vtu=None, comm=MPI.COMM_WORLD,
                      alpha_endo=FIBER_ANGLES["alpha_endo"],
                      alpha_epi=FIBER_ANGLES["alpha_epi"]):
    """Mesh, facet markers, DG0 fibres and tissue labels from an LV .vtu."""
    import dolfinx.mesh
    from scipy.spatial import cKDTree
    from cardiac_uq.lv_vtu import MARKERS, load_lv_vtu, summary

    data = load_lv_vtu(vtu_path, fiber_source="vtu" if fiber_vtu else "rule",
                       fiber_vtu=fiber_vtu, alpha_endo=alpha_endo, alpha_epi=alpha_epi)
    if comm.rank == 0:
        print(summary(data))

    if comm.rank == 0:
        cells, x = data.cells, data.points
    else:
        cells = np.empty((0, 4), dtype=np.int64)
        x = np.empty((0, 3), dtype=np.float64)
    domain = _create_mesh(comm, cells, x)

    tdim = domain.topology.dim
    fdim = tdim - 1
    tol = 1e-6 * np.ptp(data.points, axis=0).max()

    # ---- cell data: match local cells to VTU cells by centroid ------------
    imap = domain.topology.index_map(tdim)
    ncells = imap.size_local + imap.num_ghosts
    mids = dolfinx.mesh.compute_midpoints(domain, tdim, np.arange(ncells, dtype=np.int32))
    dist, cell_map = cKDTree(data.cell_centroids).query(mids)
    assert dist.max() < tol, "cell matching with the .vtu failed"

    W = fem.functionspace(domain, ("DG", 0, (3,)))
    Q0 = fem.functionspace(domain, ("DG", 0))

    def dg0_vector(values, name):
        fn = fem.Function(W, name=name)
        fn.x.array.reshape(-1, 3)[W.dofmap.list[:ncells, 0]] = values[cell_map]
        fn.x.scatter_forward()
        return fn

    def dg0_scalar(values, name):
        fn = fem.Function(Q0, name=name)
        fn.x.array[Q0.dofmap.list[:ncells, 0]] = values[cell_map]
        fn.x.scatter_forward()
        return fn

    f0 = dg0_vector(data.f0, "f0")
    s0 = dg0_vector(data.s0, "s0")
    n0 = dg0_vector(data.n0, "n0")
    tissue = dg0_scalar(data.tissue.astype(np.float64), "tissue")

    # ---- facet tags --------------------------------------------------------
    domain.topology.create_connectivity(fdim, tdim)
    ext = dolfinx.mesh.exterior_facet_indices(domain.topology)
    fmids = dolfinx.mesh.compute_midpoints(domain, fdim, ext)
    dist, j = cKDTree(data.bnd_midpoints).query(fmids)
    assert dist.size == 0 or dist.max() < tol, "facet matching failed"
    ffun = dolfinx.mesh.meshtags(domain, fdim, ext, data.bnd_markers[j].astype(np.int32))

    return _wrap(domain, ffun, MARKERS, f0, s0, n0, kind="vtu", tissue=tissue,
                 data=data, cell_map=cell_map, ncells=ncells)


# -----------------------------------------------------------------------------
# boundary condition
# -----------------------------------------------------------------------------

def fixed_base_bc(V, geo):
    """Homogeneous Dirichlet condition u = 0 on the base facets."""
    dim = geo.mesh.geometry.dim
    base_dofs = fem.locate_dofs_topological(V, geo.ffun.dim, geo.ffun.find(geo.base_marker))
    return [fem.dirichletbc(np.zeros(dim, dtype=default_scalar_type), base_dofs, V)]
