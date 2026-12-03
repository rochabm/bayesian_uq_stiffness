"""
prior.py
--------
BiLaplacian-type Gaussian prior on the log-stiffness m = ln C (P1 field).

    precision    H_prior     = R (M_L^{-1} R)^(k-1)
    covariance   Gamma_prior = H_prior^{-1} = (R^{-1} M_L)^(k-1) R^{-1}

    R    = gamma K_Theta + delta M + beta M_boundary,   beta = sqrt(gamma delta) / 1.42
    K_Theta: stiffness with  int (Theta grad q) . grad dq dx   (Theta = I: isotropic)
    M_L  = lumped mass matrix (row sums of M)

    k = 2: BiLaplacian (Matern nu = 1/2 in 3D),  k = 4: smoother (nu = 5/2).
    The Robin coefficient beta reduces the boundary inflation of the variance
    (Daon & Stadler 2018). The lumped mass is used in every operation, so
    solve(mult(v)) = v up to round-off.

Usage:
    from cardiac_uq.prior import BiLaplacianPrior, fiber_aligned_theta
    theta = fiber_aligned_theta(geo.f0, ratio)          # None for ratio = 1
    prior = BiLaplacianPrior(Va, gamma, delta, dx, domain, theta=theta, order=2)
    Hv  = prior.mult(v)                  # H_prior v
    Cv  = prior.solve(v)                 # Gamma_prior v
    z   = prior.sample(rng)              # z ~ N(0, Gamma_prior)
    var = prior.pointwise_variance()     # exact diag(Gamma_prior)

Serial only: R is copied to scipy from the local PETSc rows.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import ufl
import dolfinx.fem.petsc  # noqa: F401  (makes fem.petsc available)
from dolfinx import fem


def fiber_aligned_theta(f0, ratio):
    """Theta = I + (ratio^2 - 1) f f^T, f = f0/|f0|: correlation length along the
    fibres is `ratio` times the length across them (Bui-Thanh et al. 2013).
    Returns None (isotropic prior) for ratio = 1."""
    if ratio == 1.0:
        return None
    f = f0 / ufl.sqrt(ufl.inner(f0, f0))
    return ufl.Identity(len(f0)) + (ratio ** 2 - 1.0) * ufl.outer(f, f)


class BiLaplacianPrior:
    """
    Parameters
    ----------
    Va      : P1 function space of the parameter m
    gamma   : coefficient of the stiffness term
    delta   : coefficient of the mass term
    dx      : volume measure (as in the forward model)
    domain  : mesh (for the boundary measure; default Va.mesh)
    theta   : UFL tensor for an anisotropic prior (fiber_aligned_theta), or None
    order   : k = 2 or 4 (even)
    """

    def __init__(self, Va, gamma, delta, dx, domain=None, theta=None, order=2):
        if order % 2 or order < 2:
            raise ValueError("order must be an even number >= 2")
        domain = domain or Va.mesh
        self.order = int(order)
        self.ndofs = Va.dofmap.index_map.size_local * Va.dofmap.index_map_bs
        self.gamma, self.delta = float(gamma), float(delta)
        self.beta = np.sqrt(self.gamma * self.delta) / 1.42

        q, dq = ufl.TrialFunction(Va), ufl.TestFunction(Va)
        ds_all = ufl.Measure("ds", domain=domain)
        grad_q = ufl.grad(q) if theta is None else theta * ufl.grad(q)
        R_form = (self.gamma * ufl.inner(grad_q, ufl.grad(dq)) * dx
                  + self.delta * ufl.inner(q, dq) * dx
                  + self.beta * ufl.inner(q, dq) * ds_all)
        self._R = fem.petsc.assemble_matrix(fem.form(R_form))
        self._R.assemble()
        M = fem.petsc.assemble_matrix(fem.form(ufl.inner(q, dq) * dx))
        M.assemble()

        self._x = self._R.createVecRight()
        self._b = self._R.createVecRight()
        self._b.array[:] = 1.0
        M.mult(self._b, self._x)
        self.M_lump = np.maximum(self._x.array.copy(), 1e-30)
        M.destroy()

        # sparse LU of R (scipy), reused for every R^{-1} apply, also blocked
        ai, aj, av = self._R.getValuesCSR()
        self._lu = sla.splu(sp.csr_matrix((av, aj, ai), shape=(self.ndofs,) * 2).tocsc())

    # ---- building blocks ----------------------------------------------------

    def _R_mult(self, v):
        self._b.array[:] = v
        self._R.mult(self._b, self._x)
        return self._x.array.copy()

    def _R_solve(self, v):
        return self._lu.solve(np.asarray(v, dtype=float))

    # ---- operators ------------------------------------------------------------

    def mult(self, v):
        """H_prior v = R (M_L^{-1} R)^(k-1) v."""
        y = self._R_mult(v)
        for _ in range(self.order - 1):
            y = self._R_mult(y / self.M_lump)
        return y

    def solve(self, v):
        """Gamma_prior v = (R^{-1} M_L)^(k-1) R^{-1} v."""
        y = self._R_solve(v)
        for _ in range(self.order - 1):
            y = self._R_solve(self.M_lump * y)
        return y

    def sample(self, rng):
        """z = (R^{-1} M_L)^(k/2-1) R^{-1} M_L^{1/2} w,  w ~ N(0, I)  ->  z ~ N(0, Gamma_prior).
        Uses exactly one rng.standard_normal(ndofs) call."""
        y = self._R_solve(np.sqrt(self.M_lump) * rng.standard_normal(self.ndofs))
        for _ in range(self.order // 2 - 1):
            y = self._R_solve(self.M_lump * y)
        return y

    def pointwise_variance(self, block=256):
        """Exact diag(Gamma_prior)_i = y_i^T M_L y_i,  y_i = (R^{-1} M_L)^(k/2-1) R^{-1} e_i,
        in blocks of `block` right-hand sides (O(n * block) memory)."""
        n = self.ndofs
        d = np.empty(n)
        for s0 in range(0, n, block):
            idx = np.arange(s0, min(s0 + block, n))
            E = np.zeros((n, len(idx)))
            E[idx, np.arange(len(idx))] = 1.0
            Y = self._lu.solve(E)
            for _ in range(self.order // 2 - 1):
                Y = self._lu.solve(self.M_lump[:, None] * Y)
            d[idx] = np.einsum("ij,ij->j", Y, self.M_lump[:, None] * Y)
        return d

    def pointwise_std(self, max_dofs=None):
        """sqrt(diag(Gamma_prior)); None if max_dofs is given and ndofs exceeds it."""
        if max_dofs is not None and self.ndofs > max_dofs:
            print(f"  prior pointwise std skipped ({self.ndofs} dofs > {max_dofs})")
            return None
        return np.sqrt(np.abs(self.pointwise_variance()))
