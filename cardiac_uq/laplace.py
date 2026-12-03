"""Low-rank Laplace approximation of the posterior at the MAP point.

With the generalized eigenpairs  H_misfit u_i = lambda_i H_prior u_i  (U B-orthonormal,
B = H_prior), the Laplace posterior covariance is

    Gamma_post = (H_misfit + H_prior)^{-1} ~= Gamma_prior - U D U^T,  D = diag(lambda/(1+lambda)),

so  diag(Gamma_post) = diag(Gamma_prior) - (U**2) @ D, and a prior sample z ~ N(0, Gamma_prior)
maps to a posterior sample  m_MAP + z - U diag(1 - 1/sqrt(1+lambda)) U^T H_prior z.

    lam, U, info = generalized_eigenpairs(obj.misfit_hessian(), prior, k, p, seed)
    post = LowRankLaplace(prior, m_map, lam, U)
    post_var, n_clipped = post.pointwise_variance(prior.pointwise_variance())
    m_post = post.sample(prior.sample(rng))
"""

import time

import numpy as np
from scipy.linalg import solve_triangular


# -----------------------------------------------------------------------------
# randomized double-pass generalized eigensolver (hIPPYlib doublePassG)
# -----------------------------------------------------------------------------

def b_orthonormalize(Y, B_mult):
    """Q = Y L^{-T} with L L^T = Y^T B Y  ->  Q^T B Q = I   (CholQR, applied twice)."""
    for _ in range(2):
        BY = np.column_stack([B_mult(Y[:, i]) for i in range(Y.shape[1])])
        G = 0.5 * (Y.T @ BY + (Y.T @ BY).T)
        L = np.linalg.cholesky(G + 1e-14 * np.trace(G) / len(G) * np.eye(len(G)))
        Y = solve_triangular(L, Y.T, lower=True).T
    return Y


def double_pass_generalized(A_mult, B_mult, Binv, n, k, p, rng, report_every=20):
    """
    Largest k eigenpairs of  A u = lambda B u  (A = H_misfit, B = H_prior),
    U B-orthonormal. Cost: 2 (k + p) applications of A.
    """
    Omega = rng.standard_normal((n, k + p))
    Y = np.empty_like(Omega)
    t0 = time.perf_counter()
    for i in range(k + p):
        Y[:, i] = Binv(A_mult(Omega[:, i]))
        if report_every and (i + 1) % report_every == 0:
            el = time.perf_counter() - t0
            print(f"    pass 1: {i + 1}/{k + p}  ({el:.0f} s, "
                  f"~{el / (i + 1) * 2 * (k + p) - el:.0f} s left)")
    Qm = b_orthonormalize(Y, B_mult)
    AQ = np.empty_like(Qm)
    for i in range(k + p):
        AQ[:, i] = A_mult(Qm[:, i])
        if report_every and (i + 1) % report_every == 0:
            print(f"    pass 2: {i + 1}/{k + p}")
    T = Qm.T @ AQ
    T = 0.5 * (T + T.T)
    lam, W = np.linalg.eigh(T)
    order = np.argsort(lam)[::-1][:k]
    return lam[order], Qm @ W[:, order]


def generalized_eigenpairs(Hmisfit, prior, k, p, seed, n_check=5, report_every=20):
    """Eigenpairs of H_misfit u = lambda H_prior u at the current (MAP) point.

    k is capped at n - p. Negative eigenvalues (round-off, indefinite misfit Hessian)
    are set to 0. Returns lam (descending), U and an info dict:
      k, n_negative, lambda_min_raw, wall_time_s (eigensolver only),
      n_solver_applies (2 (k + p)), n_hessian_applies (including the checks),
      residuals (||A u - lambda B u|| / ||lambda B u|| of the first n_check pairs),
      b_orth_error (max |U^T B U - I| over the first 10 vectors).
    """
    n = prior.ndofs
    k = min(k, n - p)
    count = [0]

    def A_mult(x):
        count[0] += 1
        return Hmisfit.mult(x)

    t0 = time.perf_counter()
    lam, U = double_pass_generalized(A_mult, prior.mult, prior.solve, n, k, p,
                                     np.random.default_rng(seed), report_every=report_every)
    wall = time.perf_counter() - t0
    n_solver = count[0]
    n_neg = int(np.sum(lam < 0))
    lam_min = float(lam.min())
    lam = np.maximum(lam, 0.0)

    residuals = []
    for i in range(min(n_check, k)):
        Au, Bu = A_mult(U[:, i]), prior.mult(U[:, i])
        residuals.append(float(np.linalg.norm(Au - lam[i] * Bu)
                               / max(np.linalg.norm(lam[i] * Bu), 1e-300)))
    UtBU = U.T @ np.column_stack([prior.mult(U[:, i]) for i in range(min(k, 10))])
    b_err = float(np.abs(UtBU[:UtBU.shape[1]] - np.eye(UtBU.shape[1])).max())

    info = dict(k=int(k), n_negative=n_neg, lambda_min_raw=lam_min, wall_time_s=wall,
                n_solver_applies=n_solver, n_hessian_applies=count[0],
                residuals=residuals, b_orth_error=b_err)
    return lam, U, info


# -----------------------------------------------------------------------------
# Laplace posterior
# -----------------------------------------------------------------------------

class LowRankLaplace:
    """Gaussian N(m_map, Gamma_post) with Gamma_post = Gamma_prior - U D U^T."""

    def __init__(self, prior, m_map, lam, U):
        self.prior = prior
        self.m_map = np.asarray(m_map, dtype=float)
        self.lam = np.asarray(lam, dtype=float)
        self.U = U
        self.d = self.lam / (1.0 + self.lam)                  # posterior variance update
        self._dp = 1.0 - 1.0 / np.sqrt(1.0 + self.lam)        # sample update

    @property
    def eff_dof(self):
        """sum lambda/(1+lambda): number of data-informed directions."""
        return float(np.sum(self.d))

    def pointwise_variance(self, prior_var):
        """diag(Gamma_post) from diag(Gamma_prior); negative values (truncation) set to 0.
        Returns (post_var, number of clipped values)."""
        post_var = prior_var - (self.U ** 2) @ self.d
        n_neg = int(np.sum(post_var < 0))
        return np.maximum(post_var, 0.0), n_neg

    def sample(self, z):
        """Posterior sample from a prior sample z ~ N(0, Gamma_prior)."""
        return self.m_map + (z - self.U @ (self._dp * (self.U.T @ self.prior.mult(z))))

    def draw(self, rng, n_samples, m0):
        """Prior (m0 + z) and posterior samples from the same z's, as rows."""
        prior_s, post_s = [], []
        for _ in range(n_samples):
            z = self.prior.sample(rng)
            prior_s.append(m0 + z)
            post_s.append(self.sample(z))
        return np.array(prior_s), np.array(post_s)
