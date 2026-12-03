"""
test_prior.py
-------------
Unit tests of cardiac_uq.prior on a small unit-cube mesh (seconds, dolfinx 0.8).

    python -m tests.test_prior          # or: pytest tests/test_prior.py
"""

import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import fem, mesh

from cardiac_uq.prior import BiLaplacianPrior, fiber_aligned_theta

GAMMA, DELTA = 0.5, 0.2


def setup(order=2, theta=None, n=4, with_space=False):
    domain = mesh.create_unit_cube(MPI.COMM_SELF, n, n, n)
    Va = fem.functionspace(domain, ("Lagrange", 1))
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 4})
    prior = BiLaplacianPrior(Va, GAMMA, DELTA, dx, domain, theta=theta, order=order)
    return (prior, Va) if with_space else prior


def dense_covariance(prior):
    n = prior.ndofs
    return np.column_stack([prior.solve(np.eye(n)[:, j]) for j in range(n)])


# round-off grows with the order: cond(H_prior) ~ cond(R)^order
TOL_INVERSE = {2: 1e-10, 4: 1e-8}


def test_solve_inverts_mult():
    rng = np.random.default_rng(0)
    for order in (2, 4):
        p = setup(order)
        v = rng.standard_normal(p.ndofs)
        tol = TOL_INVERSE[order]
        err = np.linalg.norm(p.solve(p.mult(v)) - v) / np.linalg.norm(v)
        assert err < tol, f"order {order}: |solve(mult(v)) - v| / |v| = {err:.2e}"
        err = np.linalg.norm(p.mult(p.solve(v)) - v) / np.linalg.norm(v)
        assert err < tol, f"order {order}: |mult(solve(v)) - v| / |v| = {err:.2e}"


def test_mult_symmetric_positive():
    rng = np.random.default_rng(1)
    for order in (2, 4):
        p = setup(order)
        u, v = rng.standard_normal((2, p.ndofs))
        a, b = u @ p.mult(v), v @ p.mult(u)
        assert abs(a - b) <= 1e-10 * max(abs(a), abs(b)), f"order {order}: not symmetric"
        assert u @ p.mult(u) > 0, f"order {order}: not positive"


def test_pointwise_variance_exact():
    for order in (2, 4):
        p = setup(order)
        diag = np.diag(dense_covariance(p))
        for block in (7, 256):                       # block size must not matter
            var = p.pointwise_variance(block=block)
            err = np.abs(var - diag).max() / diag.max()
            assert err < 1e-10, f"order {order}, block {block}: rel. error {err:.2e}"
        std = p.pointwise_std()
        assert np.allclose(std, np.sqrt(diag)), f"order {order}: pointwise_std"
        assert p.pointwise_std(max_dofs=p.ndofs - 1) is None


def test_samples_have_prior_variance():
    for order in (2, 4):
        p = setup(order)
        rng = np.random.default_rng(2)
        Z = np.array([p.sample(rng) for _ in range(4000)])
        rel = np.abs(Z.var(axis=0) / p.pointwise_variance() - 1.0)
        # 4000 samples: relative error of a variance ~ sqrt(2/4000) = 0.022
        assert rel.mean() < 0.05, f"order {order}: mean rel. error {rel.mean():.3f}"
        assert np.abs(Z.mean(axis=0)).max() < 6 * np.sqrt(p.pointwise_variance().max() / 4000)


def test_sample_uses_one_normal_draw():
    """Reproducibility of the paper runs: one rng.standard_normal(ndofs) per sample."""
    p = setup(2)
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    p.sample(r1)
    r2.standard_normal(p.ndofs)
    assert r1.standard_normal() == r2.standard_normal()


def test_fiber_aligned_theta():
    assert fiber_aligned_theta(None, 1.0) is None

    theta = fiber_aligned_theta(ufl.as_vector((1.0, 0.0, 0.0)), 3.0)   # fibres along x
    p, Va = setup(2, theta=theta, with_space=True)
    rng = np.random.default_rng(4)
    v = rng.standard_normal(p.ndofs)
    assert np.linalg.norm(p.solve(p.mult(v)) - v) < 1e-10 * np.linalg.norm(v)
    # longer correlation along x than along y, from the covariance column at the centre
    x = Va.tabulate_dof_coordinates()[:, :3]
    C = dense_covariance(p)
    c = np.argmin(np.linalg.norm(x - 0.5, axis=1))
    along = [j for j in range(len(x)) if abs(x[j, 1] - x[c, 1]) < 1e-9
             and abs(x[j, 2] - x[c, 2]) < 1e-9 and abs(abs(x[j, 0] - x[c, 0]) - 0.25) < 1e-9]
    across = [j for j in range(len(x)) if abs(x[j, 0] - x[c, 0]) < 1e-9
              and abs(x[j, 2] - x[c, 2]) < 1e-9 and abs(abs(x[j, 1] - x[c, 1]) - 0.25) < 1e-9]
    corr = C[c] / np.sqrt(np.diag(C)[c] * np.diag(C))
    assert corr[along].mean() > corr[across].mean(), "no anisotropy along the fibres"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as err:
            failed += 1
            print(f"  FAIL  {t.__name__}: {err}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
