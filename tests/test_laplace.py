"""
test_laplace.py
---------------
Unit tests of cardiac_uq.laplace with small dense matrices (no dolfinx needed):
generalized eigenpairs, posterior variance and the sample map against the exact
Gaussian posterior  Gamma_post = (A + B)^{-1}  (A = misfit Hessian, B = prior precision).

    python -m tests.test_laplace          # or: pytest tests/test_laplace.py
"""

import numpy as np
from scipy.linalg import eigh

from cardiac_uq.laplace import LowRankLaplace, b_orthonormalize, generalized_eigenpairs

N, RANK = 60, 12


class DensePrior:
    def __init__(self, B, seed=0):
        self.B, self.ndofs = B, len(B)
        self.Gamma = np.linalg.inv(B)
        self._L = np.linalg.cholesky(self.Gamma)

    def mult(self, x):
        return self.B @ x

    def solve(self, x):
        return np.linalg.solve(self.B, x)

    def sample(self, rng):
        return self._L @ rng.standard_normal(self.ndofs)


class DenseOp:
    def __init__(self, A):
        self.A = A

    def mult(self, x):
        return self.A @ x


def problem(seed=0, rank=RANK):
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    B = Q @ np.diag(np.linspace(1.0, 5.0, N)) @ Q.T                 # SPD prior precision
    G = rng.standard_normal((rank, N))
    A = G.T @ np.diag(np.logspace(3, -1, rank)) @ G                   # low-rank misfit Hessian
    return DensePrior(B), DenseOp(A)


def test_b_orthonormalize():
    prior, _ = problem()
    Y = np.random.default_rng(1).standard_normal((N, 8))
    Q = b_orthonormalize(Y, prior.mult)
    assert np.abs(Q.T @ prior.B @ Q - np.eye(8)).max() < 1e-12
    # same span
    P = Q @ np.linalg.lstsq(Q, Y, rcond=None)[0]
    assert np.abs(P - Y).max() < 1e-10


def test_eigenpairs_exact_for_low_rank():
    prior, Hm = problem()
    lam, U, info = generalized_eigenpairs(Hm, prior, RANK, 10, seed=3, report_every=0)
    exact = eigh(Hm.A, prior.B, eigvals_only=True)[::-1][:RANK]
    assert np.allclose(lam, exact, rtol=1e-8), (lam[:3], exact[:3])
    assert info["k"] == RANK and info["n_solver_applies"] == 2 * (RANK + 10)
    assert info["n_hessian_applies"] == 2 * (RANK + 10) + min(5, RANK)
    assert max(info["residuals"]) < 1e-8 and info["b_orth_error"] < 1e-10
    assert np.all(lam >= 0)


def test_k_capped_and_negatives_clipped():
    prior, Hm = problem()
    Hneg = DenseOp(-2.0 * prior.B)                       # all eigenvalues = -2
    lam, U, info = generalized_eigenpairs(Hneg, prior, N, 10, seed=3, report_every=0)
    assert info["k"] == N - 10 and lam.shape == (N - 10,)
    assert np.all(lam == 0.0) and info["n_negative"] == N - 10
    assert abs(info["lambda_min_raw"] + 2.0) < 1e-8


def test_posterior_variance_and_samples_exact():
    prior, Hm = problem()
    lam, U, _ = generalized_eigenpairs(Hm, prior, RANK, 10, seed=3, report_every=0)
    m_map = np.linspace(0.5, 1.5, N)
    post = LowRankLaplace(prior, m_map, lam, U)
    Gamma_post = np.linalg.inv(Hm.A + prior.B)
    var, n_clip = post.pointwise_variance(np.diag(prior.Gamma))
    assert n_clip == 0 and np.allclose(var, np.diag(Gamma_post), rtol=1e-8, atol=1e-12)
    assert abs(post.eff_dof - np.sum(lam / (1 + lam))) < 1e-12
    # the sample map S z (z ~ N(0, Gamma_prior)) has covariance S Gamma_prior S^T = Gamma_post
    S = np.column_stack([post.sample(e) - m_map for e in np.eye(N)])
    assert np.allclose(S @ prior.Gamma @ S.T, Gamma_post, rtol=1e-8, atol=1e-12)


def test_draw_uses_the_same_z():
    prior, Hm = problem()
    lam, U, _ = generalized_eigenpairs(Hm, prior, RANK, 10, seed=3, report_every=0)
    post = LowRankLaplace(prior, np.zeros(N), lam, U)
    pr, po = post.draw(np.random.default_rng(7), 5, 0.7)
    rng = np.random.default_rng(7)
    for i in range(5):
        z = prior.sample(rng)
        assert np.array_equal(pr[i], 0.7 + z) and np.array_equal(po[i], post.sample(z))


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
