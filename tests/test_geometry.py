"""
test_geometry.py
----------------
Unit tests of cardiac_uq.truth and cardiac_uq.geometry (seconds, dolfinx 0.8).
The .vtu test runs only if data/lv_patient_7_tissue.vtu is present (a few seconds more).

    python -m tests.test_geometry          # or: pytest tests/test_geometry.py
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh

from cardiac_uq.geometry import BASE_MARKER, ENDO_MARKER, fixed_base_bc, load_geometry
from cardiac_uq.truth import inclusion_field, true_stiffness

PATIENT_VTU = Path("data/lv_patient_7_tissue.vtu")


def box_geo(p0=(0, 0, 0), p1=(1, 1, 1), n=4, tissue=None):
    """A geometry-like object on a box: base = facets at x = p0[0]."""
    domain = mesh.create_box(MPI.COMM_SELF, [np.array(p0, float), np.array(p1, float)], [n] * 3)
    tdim = domain.topology.dim
    base = mesh.locate_entities_boundary(domain, tdim - 1, lambda x: np.isclose(x[0], p0[0]))
    ffun = mesh.meshtags(domain, tdim - 1, np.sort(base),
                         np.full(len(base), BASE_MARKER, dtype=np.int32))
    ncells = domain.topology.index_map(tdim).size_local
    data = None
    if tissue is not None:
        data = SimpleNamespace(points=domain.geometry.x.copy(),
                               cells=np.asarray(domain.geometry.dofmap, dtype=np.int64),
                               tissue=tissue)
    return SimpleNamespace(mesh=domain, ffun=ffun, base_marker=BASE_MARKER,
                           endo_marker=ENDO_MARKER, tissue=None, data=data,
                           cell_map=np.arange(ncells), ncells=ncells)


def test_linear_truth():
    geo = box_geo(p0=(-3, 0, 0), p1=(5, 1, 1))
    C = true_stiffness(geo, "linear")
    x = C.function_space.tabulate_dof_coordinates()[:, 0]
    expected = 2.0 + (x - x.min()) / (x.max() - x.min())
    assert np.allclose(C.x.array, expected, rtol=0, atol=1e-14)
    assert abs(C.x.array.min() - 2.0) < 1e-14 and abs(C.x.array.max() - 3.0) < 1e-14


def test_inclusion_truth():
    centre = np.array([-5.0, -2.0, -9.0])
    geo = box_geo(p0=centre - 12, p1=centre + 12, n=8)
    C = true_stiffness(geo, "inclusion")
    r = np.linalg.norm(C.function_space.tabulate_dof_coordinates() - centre, axis=1)
    assert np.allclose(C.x.array[r <= 5.0], 6.0) and np.allclose(C.x.array[r >= 10.0], 2.0)
    mid = (r > 5.0) & (r < 10.0)
    assert mid.any() and np.all((C.x.array[mid] > 2.0) & (C.x.array[mid] < 6.0))
    # monotone in r and continuous at both radii
    rr = np.linspace(0, 15, 3001)
    pts = np.vstack([centre[0] + rr, np.full_like(rr, centre[1]), np.full_like(rr, centre[2])])
    c = inclusion_field(pts)
    assert np.all(np.diff(c) <= 1e-12) and np.abs(np.diff(c)).max() < 0.01
    # "fibrosis" is the old name of the same field
    assert np.array_equal(true_stiffness(geo, "fibrosis").x.array, C.x.array)


def test_tissue_truth():
    ncells = box_geo().ncells
    tissue = (np.arange(ncells) % 5).astype(np.int32) % 3        # labels 0, 1, 2
    geo = box_geo(tissue=tissue)
    c_cells = np.where(np.isin(tissue, (1, 2)), 2.0 * 3.0, 2.0)
    C0 = true_stiffness(geo, "tissue", space="DG0", c_healthy=2.0, fibrosis_factor=3.0)
    V0 = C0.function_space
    assert np.allclose(C0.x.array[V0.dofmap.list[:ncells, 0]], c_cells, rtol=0, atol=0)
    C1 = true_stiffness(geo, "tissue", space="P1", c_healthy=2.0, fibrosis_factor=3.0)
    cells, pts = geo.data.cells, geo.data.points
    nodal = np.array([c_cells[np.any(cells == k, axis=1)].mean() for k in range(len(pts))])
    x1 = C1.function_space.tabulate_dof_coordinates()
    k = [np.argmin(np.linalg.norm(pts - xi, axis=1)) for xi in x1]
    assert np.allclose(C1.x.array, nodal[k], rtol=0, atol=1e-13)


def test_errors():
    geo = box_geo()
    for case, space in (("tissue", "DG0"), ("linear", "DG0"), ("nonsense", "P1")):
        try:
            true_stiffness(geo, case, space=space)
        except ValueError:
            continue
        raise AssertionError(f"true_stiffness accepted case={case!r}, space={space!r}")


def test_fixed_base_bc():
    geo = box_geo()
    V = fem.functionspace(geo.mesh, ("Lagrange", 1, (3,)))
    bcs = fixed_base_bc(V, geo)
    u = fem.Function(V)
    u.x.array[:] = 1.0
    fem.set_bc(u.x.array, bcs)
    x = V.tabulate_dof_coordinates()
    on_base = np.isclose(x[:, 0], 0.0)
    vals = u.x.array.reshape(-1, 3)
    assert np.all(vals[on_base] == 0.0) and np.all(vals[~on_base] == 1.0)


def test_patient_vtu():
    if not PATIENT_VTU.exists():
        print(f"    (skipped: {PATIENT_VTU} not found)")
        return
    geo = load_geometry(PATIENT_VTU, comm=MPI.COMM_SELF)
    assert geo.kind == "vtu" and (geo.base_marker, geo.endo_marker) == (5, 6)
    for m in (5, 6, 7):
        assert len(geo.ffun.find(m)) > 0, f"no facets with marker {m}"
    nc = geo.ncells
    for f in (geo.f0, geo.s0, geo.n0):
        norms = np.linalg.norm(f.x.array.reshape(-1, 3)[:nc], axis=1)
        assert np.allclose(norms, 1.0, atol=1e-8), "fibre fields are not unit vectors"
    labels = set(np.unique(geo.data.tissue))
    assert labels <= {0, 1, 2} and len(labels) > 1, f"tissue labels {labels}"
    C = true_stiffness(geo, "tissue", space="DG0")
    assert set(np.round(np.unique(C.x.array), 12)) == {2.0, 6.0}
    C = true_stiffness(geo, "linear")                      # synthetic fields work too
    assert abs(C.x.array.min() - 2.0) < 1e-12 and abs(C.x.array.max() - 3.0) < 1e-12


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except (AssertionError, RuntimeError, ValueError) as err:
            failed += 1
            print(f"  FAIL  {t.__name__}: {err}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
