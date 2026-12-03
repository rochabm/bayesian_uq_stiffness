"""
test_objective.py
-----------------
Unit tests of cardiac_uq.objective on a pressure-loaded unit cube (about a minute,
dolfinx 0.8): caching and counters, adjoint gradient and Hessian against finite
differences, zero objective and gradient at the truth with exact data.

    python -m tests.test_objective          # or: pytest tests/test_objective.py
"""

from types import SimpleNamespace

import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import default_scalar_type, fem, mesh

from cardiac_uq.geometry import fixed_base_bc
from cardiac_uq.model import PassiveFilling, newton_solver, solve_load_path
from cardiac_uq.objective import MAPObjective
from cardiac_uq.observations import PointObservations
from cardiac_uq.prior import BiLaplacianPrior
from cardiac_uq.utils import select_distributed_nodes

BASE, ENDO = 5, 6
LOAD, STEPS = -0.3, 2


def setup(exact_prior_mean=False):
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 3, 3, 3)
    tdim = domain.topology.dim
    base = mesh.locate_entities_boundary(domain, tdim - 1, lambda x: np.isclose(x[0], 0.0))
    endo = mesh.locate_entities_boundary(domain, tdim - 1, lambda x: np.isclose(x[0], 1.0))
    facets = np.concatenate([base, endo])
    vals = np.concatenate([np.full(len(base), BASE), np.full(len(endo), ENDO)]).astype(np.int32)
    order = np.argsort(facets)
    ffun = mesh.meshtags(domain, tdim - 1, facets[order], vals[order])
    geo = SimpleNamespace(mesh=domain, ffun=ffun, base_marker=BASE, endo_marker=ENDO)

    V = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    Va = fem.functionspace(domain, ("Lagrange", 1))
    uh, m = fem.Function(V), fem.Function(Va)
    bcs = fixed_base_bc(V, geo)
    fibers = tuple(fem.Constant(domain, default_scalar_type(e)) for e in np.eye(3))
    model = PassiveFilling(uh, fibers, ufl.exp(m), 100.0, ffun, ENDO)

    def solve(u):
        solver = newton_solver(model.residual, u, bcs, atol=1e-12, rtol=1e-12,
                               linear_solver="lu")
        solve_load_path(solver, u, model.p_endo, LOAD, STEPS)

    nodes, _ = select_distributed_nodes(domain.geometry.x, N=8, seed=42)
    obs = PointObservations(domain, nodes, model.dx, noise_std=0.01)
    x = Va.tabulate_dof_coordinates()
    m_true = np.log(2.0 + x[:, 0] + 0.5 * x[:, 1])

    # exact data at m_true
    m.x.array[:] = m_true
    uh.x.array[:] = 0.0
    solve(uh)
    F_all = fem.Function(obs.TT)
    ip = obs.TT.element.interpolation_points
    F_all.interpolate(fem.Expression(model.F, ip() if callable(ip) else ip))
    obs.set_data_from_field(F_all)

    prior = BiLaplacianPrior(Va, 0.1, 1.0, model.dx, domain)
    m0 = m_true.copy() if exact_prior_mean else np.full(len(m_true), np.log(2.5))
    obj = MAPObjective(model.residual, obs.misfit(model.F), uh, m, bcs, prior, m0, solve, ffun)
    return obj, m_true


def test_caching_and_counters():
    obj, m_true = setup()
    x = m_true + 0.1
    J1 = obj.eval_J(x)
    g1 = obj.eval_grad(x)
    J2 = obj.eval_J(x.copy())
    assert obj.n_forward == 1 and J1 == J2
    g1[:] = 0.0                                   # eval_grad returns a copy
    assert np.abs(obj.eval_grad(x)).max() > 0
    obj.eval_J(x + 1e-3)
    assert obj.n_forward == 2
    H = obj.build_hop()
    H.mult(np.ones_like(x))
    H.mult(np.ones_like(x))
    assert obj.n_hessvec == 2
    obj.reset()
    assert obj.n_forward == 0 and obj.n_hessvec == 0 and obj.x is None


def test_gradient_and_hessian_fd():
    obj, m_true = setup()
    x = m_true + 0.2 * np.sin(3 * np.arange(len(m_true)))
    h = np.cos(np.arange(len(m_true)))
    h /= np.linalg.norm(h)
    g = obj.eval_grad(x)
    Hh = obj.build_hop().mult(h)                  # at x (state, adjoint consistent)
    eps = 1e-4
    Jp, gp = obj.eval_J(x + eps * h), obj.eval_grad(x + eps * h)
    Jm, gm = obj.eval_J(x - eps * h), obj.eval_grad(x - eps * h)
    dJ_fd = (Jp - Jm) / (2 * eps)
    err_g = abs(dJ_fd - g @ h) / abs(g @ h)
    assert err_g < 1e-6, f"gradient: FD {dJ_fd:.10e} vs adjoint {g @ h:.10e} (rel {err_g:.1e})"
    Hh_fd = (gp - gm) / (2 * eps)
    err_h = np.linalg.norm(Hh_fd - Hh) / np.linalg.norm(Hh)
    assert err_h < 1e-5, f"Hessian: |FD - H h| / |H h| = {err_h:.1e}"


def test_zero_at_truth():
    obj, m_true = setup(exact_prior_mean=True)
    J = obj.eval_J(m_true)
    g = obj.eval_grad(m_true)
    assert J < 1e-16, f"J(m_true) = {J:.2e} with exact data and m0 = m_true"
    assert np.abs(g).max() < 1e-8, f"|g(m_true)|_inf = {np.abs(g).max():.2e}"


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
