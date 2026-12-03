"""
test_observations.py
--------------------
Unit tests of cardiac_uq.observations on a small unit-cube mesh (seconds, dolfinx 0.8).

    python -m tests.test_observations          # or: pytest tests/test_observations.py
"""

import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import fem, mesh

from cardiac_uq.observations import (PointObservations, add_noise, check_dof_geometry_order,
                                     likelihood_std, node_cells)
from cardiac_uq.utils import compute_Fh, select_distributed_nodes

N_POINTS = 10
NOISE_STD = 0.05


def _interp_pts(space):
    ip = space.element.interpolation_points
    return ip() if callable(ip) else ip


def setup(weight="pointwise", n=6, seed=0):
    """Mesh, a random P1 displacement u, its F = I + grad(u) in DG0, and observations."""
    domain = mesh.create_unit_cube(MPI.COMM_SELF, n, n, n)
    dim = domain.geometry.dim
    V = fem.functionspace(domain, ("Lagrange", 1, (dim,)))
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 4})
    u = fem.Function(V)
    u.x.array[:] = 0.05 * np.random.default_rng(seed).standard_normal(u.x.array.size)
    nodes, _ = select_distributed_nodes(domain.geometry.x, N=N_POINTS, seed=42)
    obs = PointObservations(domain, nodes, dx, noise_std=NOISE_STD, weight=weight)
    F = ufl.Identity(dim) + ufl.grad(u)
    F_field = fem.Function(obs.TT)
    F_field.interpolate(fem.Expression(F, _interp_pts(obs.TT)))
    return domain, V, u, F, F_field, obs


def test_misfit_is_pointwise_sum():
    domain, V, u, F, F_field, obs = setup()
    Fd = np.eye(3) + 0.1 * np.random.default_rng(1).standard_normal((obs.n_points, 3, 3))
    obs.set_data(Fd)
    phi = fem.assemble_scalar(fem.form(obs.misfit(F)))
    Fj = obs.values(F_field)
    expected = 0.5 / NOISE_STD ** 2 * np.sum((Fj - Fd) ** 2)
    assert abs(phi - expected) <= 1e-10 * expected, f"Phi = {phi:.12e}, sum = {expected:.12e}"


def test_misfit_legacy_weight():
    domain, V, u, F, F_field, obs = setup(weight="legacy")
    Fd = np.eye(3) + 0.1 * np.random.default_rng(1).standard_normal((obs.n_points, 3, 3))
    obs.set_data(Fd)
    phi = fem.assemble_scalar(fem.form(obs.misfit(F)))
    Fj = obs.values(F_field)
    sq = np.sum((Fj - Fd) ** 2, axis=(1, 2))
    expected = 0.5 / NOISE_STD ** 2 / obs.volume * np.sum(obs.cell_volumes * sq)
    assert abs(obs.volume - 1.0) < 1e-12, f"|Omega| = {obs.volume}"
    assert abs(phi - expected) <= 1e-10 * expected, f"Phi = {phi:.12e}, expected {expected:.12e}"


def test_zero_misfit_at_exact_data():
    domain, V, u, F, F_field, obs = setup()
    obs.set_data_from_field(F_field)
    assert np.allclose(obs.values(obs.Fd), obs.values(F_field), rtol=0, atol=0)
    phi = fem.assemble_scalar(fem.form(obs.misfit(F)))
    assert abs(phi) < 1e-20, f"Phi = {phi:.3e} with exact data"


def test_noise_std_scales_misfit():
    domain, V, u, F, F_field, obs = setup()
    obs.set_data(np.tile(np.eye(3), (obs.n_points, 1, 1)))
    form = fem.form(obs.misfit(F))
    phi1 = fem.assemble_scalar(form)
    obs.set_noise_std(2 * NOISE_STD)
    phi2 = fem.assemble_scalar(form)
    assert abs(phi1 / phi2 - 4.0) < 1e-12, f"ratio {phi1 / phi2}"


def test_values_match_compute_Fh():
    """The cell F used in Phi equals the F that the forward scripts store as data."""
    domain, V, u, F, F_field, obs = setup()
    check_dof_geometry_order(V, domain, obs.nodes)      # compute_Fh needs this ordering
    Fh = compute_Fh(domain, u, obs.nodes)
    err = np.abs(Fh - obs.values(F_field)).max()
    assert err < 1e-12, f"max |compute_Fh - F_cell| = {err:.2e}"


def test_indicator_and_weight_support():
    domain, V, u, F, F_field, obs = setup()
    assert int(obs.indicator.x.array.sum()) == obs.n_points
    assert np.count_nonzero(obs.weight.x.array) == obs.n_points
    for j, cell in enumerate(obs.cells):                # weight = 1/|K_j| on cell j
        c = obs.W0.dofmap.cell_dofs(cell)[0]
        assert abs(obs.weight.x.array[c] * obs.cell_volumes[j] - 1.0) < 1e-12


def test_errors():
    domain, V, u, F, F_field, obs = setup()
    try:
        obs.set_data(np.zeros((obs.n_points - 1, 3, 3)))
    except RuntimeError:
        pass
    else:
        raise AssertionError("set_data accepted the wrong number of points")
    try:
        node_cells(domain, [obs.nodes[0], obs.nodes[0]])
    except RuntimeError:
        pass
    else:
        raise AssertionError("two points in one cell were accepted")


def test_add_noise_matches_old_code():
    rng = np.random.default_rng(3)
    Fd = np.eye(3) + 0.1 * rng.standard_normal((N_POINTS, 3, 3))
    level, seed = 0.02, 7
    # the code that was repeated in the scripts
    F_scale = float(np.sqrt(np.mean((Fd - np.eye(3)) ** 2)))
    sigma = level * F_scale
    old = Fd + sigma * np.random.default_rng(seed).standard_normal(Fd.shape)
    new, s, fs = add_noise(Fd, level, seed)
    assert np.array_equal(new, old) and s == sigma and fs == F_scale
    clean, s0, _ = add_noise(Fd, 0.0, seed)
    assert np.array_equal(clean, Fd) and s0 == 0.0


def test_likelihood_std():
    assert likelihood_std(0.1, 0.5, True) == 0.1
    assert likelihood_std(0.1, 0.5, False) == 0.5
    assert likelihood_std(0.0, 0.5, True) == 0.5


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
