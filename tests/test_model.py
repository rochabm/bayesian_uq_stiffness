"""
test_model.py
-------------
Unit tests of cardiac_uq.model (seconds, dolfinx 0.8):

  * the load-stepping logic (fixed steps, step cutting) with a fake Newton solver;
  * the Holzapfel-Ogden energy against a numpy evaluation at a homogeneous deformation;
  * a small pressure problem on a unit cube: zero load, fixed vs step-cutting paths.

    python -m tests.test_model          # or: pytest tests/test_model.py
"""

from types import SimpleNamespace

import numpy as np
from mpi4py import MPI
import dolfinx.fem.petsc  # noqa: F401  (fem.petsc)
from dolfinx import default_scalar_type, fem, mesh

from cardiac_uq.model import HO_B, PassiveFilling, newton_solver, solve_load_path

BASE, ENDO = 1, 2
KAPPA = 100.0


# ----------------------------------------------------------------------------
# load stepping with a fake solver
# ----------------------------------------------------------------------------

class FakeU:
    """Stands in for a fem.Function: u.x.array holds the last converged load."""
    def __init__(self):
        self.x = SimpleNamespace(array=np.zeros(1), scatter_forward=lambda: None)


class FakeSolver:
    """Converges iff the load increment since the last converged state <= max_inc."""
    def __init__(self, p, u, max_inc, raise_on_fail=False):
        self.p, self.u, self.max_inc, self.raise_on_fail = p, u, max_inc, raise_on_fail
        self.calls = []

    def solve(self, u):
        load = float(self.p.value)
        self.calls.append(load)
        if abs(load - u.x.array[0]) <= self.max_inc + 1e-14:
            u.x.array[0] = load
            return 1, True
        u.x.array[0] = np.nan                       # a failed solve leaves garbage
        if self.raise_on_fail:
            raise RuntimeError("Newton solver did not converge")
        return 5, False


def test_fixed_steps_levels():
    for include_zero, expected in ((False, np.linspace(0, -3.0, 6)[1:]),
                                   (True, np.linspace(0, -3.0, 5))):
        p, u = SimpleNamespace(value=0.0), FakeU()
        s = FakeSolver(p, u, max_inc=10.0)
        seen = []
        solve_load_path(s, u, p, -3.0, 5, include_zero=include_zero,
                        on_step=lambda k, load: seen.append((k, load)))
        assert np.array_equal(s.calls, expected), (include_zero, s.calls)
        assert [k for k, _ in seen] == list(range(len(expected)))
        assert np.array_equal([l for _, l in seen], expected)


def test_fixed_steps_failure_raises():
    p, u = SimpleNamespace(value=0.0), FakeU()
    try:
        solve_load_path(FakeSolver(p, u, max_inc=0.1), u, p, -3.0, 5)
    except RuntimeError:
        return
    raise AssertionError("a failed fixed step did not raise")


def test_step_cutting_recovers():
    for raise_on_fail in (False, True):
        target = -10.0
        p, u = SimpleNamespace(value=0.0), FakeU()
        s = FakeSolver(p, u, max_inc=0.3, raise_on_fail=raise_on_fail)   # 0.03 of target
        seen, cuts = [], []
        solve_load_path(s, u, p, target, 10, step_cutting=True,
                        on_step=lambda k, load: seen.append(load), on_cut=cuts.append)
        assert cuts, "no step was cut"
        assert abs(u.x.array[0] - target) < 1e-12, f"final load {u.x.array[0]}"
        assert np.allclose(seen, np.linspace(0, target, 11)[1:], rtol=0, atol=1e-12), seen
        # every attempted increment from a restored state was within reach or halved
        assert not np.isnan(u.x.array[0])


def test_step_cutting_gives_up():
    p, u = SimpleNamespace(value=0.0), FakeU()
    try:
        solve_load_path(FakeSolver(p, u, max_inc=1e-6), u, p, -10.0, 2,
                        step_cutting=True, min_dlam=1e-3)
    except RuntimeError:
        return
    raise AssertionError("step cutting did not give up below min_dlam")


def test_step_cutting_include_zero():
    p, u = SimpleNamespace(value=0.0), FakeU()
    seen = []
    solve_load_path(FakeSolver(p, u, max_inc=10.0), u, p, -3.0, 4, include_zero=True,
                    step_cutting=True, on_step=lambda k, load: seen.append((k, load)))
    assert [k for k, _ in seen] == [0, 1, 2, 3]
    assert np.allclose([l for _, l in seen], np.linspace(0, -3.0, 4), rtol=0, atol=1e-12)


# ----------------------------------------------------------------------------
# finite element model on a unit cube
# ----------------------------------------------------------------------------

def cube(n=3, stiffness=2.0):
    domain = mesh.create_unit_cube(MPI.COMM_SELF, n, n, n)
    tdim = domain.topology.dim
    base = mesh.locate_entities_boundary(domain, tdim - 1, lambda x: np.isclose(x[0], 0.0))
    endo = mesh.locate_entities_boundary(domain, tdim - 1, lambda x: np.isclose(x[0], 1.0))
    facets = np.concatenate([base, endo])
    values = np.concatenate([np.full(len(base), BASE), np.full(len(endo), ENDO)]).astype(np.int32)
    order = np.argsort(facets)
    tags = mesh.meshtags(domain, tdim - 1, facets[order], values[order])
    V = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    u = fem.Function(V)
    fibers = tuple(fem.Constant(domain, default_scalar_type(e)) for e in np.eye(3))
    C = fem.Constant(domain, default_scalar_type(stiffness))
    model = PassiveFilling(u, fibers, C, KAPPA, tags, ENDO)
    base_dofs = fem.locate_dofs_topological(V, tdim - 1, tags.find(BASE))
    bcs = [fem.dirichletbc(np.zeros(3, dtype=default_scalar_type), base_dofs, V)]
    return domain, V, u, model, bcs


def ho_energy(G, C, kappa=KAPPA):
    J = np.linalg.det(G)
    E = 0.5 * (J ** (-2 / 3) * G.T @ G - np.eye(3))
    Q = (HO_B["bf"] * E[0, 0] ** 2
         + HO_B["bt"] * (E[1, 1] ** 2 + E[2, 2] ** 2 + E[1, 2] ** 2 + E[2, 1] ** 2)
         + HO_B["bfs"] * (E[0, 1] ** 2 + E[1, 0] ** 2 + E[0, 2] ** 2 + E[2, 0] ** 2))
    return C / 2 * (np.exp(Q) - 1) + kappa * (J * np.log(J) - J + 1)


def test_energy_homogeneous_deformation():
    domain, V, u, model, bcs = cube(stiffness=2.0)
    G = np.array([[1.10, 0.05, 0.02], [0.03, 0.95, 0.04], [0.01, 0.02, 1.02]])
    u.interpolate(lambda x: (G - np.eye(3)) @ x)
    W = fem.assemble_scalar(fem.form(model.energy * model.dx))     # |Omega| = 1
    expected = ho_energy(G, 2.0)
    assert abs(W - expected) <= 1e-12 * abs(expected), f"W = {W:.15e}, numpy {expected:.15e}"


def test_zero_load_keeps_zero():
    domain, V, u, model, bcs = cube()
    solver = newton_solver(model.residual, u, bcs, linear_solver="lu")
    model.p_endo.value = 0.0
    its, converged = solver.solve(u)
    assert converged and np.abs(u.x.array).max() == 0.0


def test_fixed_and_cutting_paths_agree():
    sols = {}
    for cutting in (False, True):
        domain, V, u, model, bcs = cube()
        solver = newton_solver(model.residual, u, bcs, linear_solver="lu")
        solve_load_path(solver, u, model.p_endo, -0.5, 5, step_cutting=cutting)
        sols[cutting] = u.x.array.copy()
        assert np.abs(u.x.array).max() > 1e-3, "the pressure did not deform the cube"
        r = fem.petsc.assemble_vector(fem.form(model.residual))
        fem.petsc.set_bc(r, bcs, u.x.petsc_vec, -1.0)    # Dirichlet rows: u - g = 0
        assert r.norm() < 1e-7, f"residual norm {r.norm():.2e} at the solution"
    diff = np.abs(sols[True] - sols[False]).max()
    assert diff < 1e-10, f"fixed and step-cutting paths differ by {diff:.2e}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except (AssertionError, RuntimeError) as err:
            failed += 1
            print(f"  FAIL  {t.__name__}: {err}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
