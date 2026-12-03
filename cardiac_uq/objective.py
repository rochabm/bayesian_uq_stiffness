"""The MAP objective in m = ln C, its adjoint gradient and Hessian.

    J(m) = Phi(u(m)) + 1/2 (m - m0)^T H_prior (m - m0)

with u(m) the solution of the forward problem residual(u, m) = 0.

    obj = MAPObjective(model.residual, Phi, uh, m_fun, bcs, prior, m0, solve_forward)
    obj.eval_J(x), obj.eval_grad(x)       # one forward + one adjoint solve per new x
    H = obj.build_hop()                   # H v = H_misfit v + H_prior v at the last x
    Hm = obj.misfit_hessian()             # data-misfit part only (for the eigensolver)

The forward and adjoint solves are done once per point x (exact comparison with
the cached point); the state u, the parameter m and the adjoint lambda are left
at the last point, which is where the Hessian operators are built.
Counters: n_forward (forward solves), n_hessvec (applies of build_hop operators).
"""

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem

from cardiac_uq.hessian import HessianOperator

# adjoint solve: direct (MUMPS) -> gradient accurate to round-off
ADJOINT_LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


class FullHessian:
    """H v = H_misfit v + H_prior v  (counts Hessian-vector products in obj.n_hessvec)."""

    def __init__(self, Hmisfit, prior, obj):
        self._Hm, self._prior, self._obj = Hmisfit, prior, obj
        self.ndofs_m = Hmisfit.ndofs_m

    def mult(self, x):
        self._obj.n_hessvec += 1
        return self._Hm.mult(x) + self._prior.mult(x)


class MAPObjective:
    """residual : UFL residual of the forward problem in (u, m)
    misfit      : UFL form of Phi(u)
    u, m        : fem.Functions of the state (vector P1) and the parameter (P1)
    bcs         : Dirichlet conditions of the state
    prior       : cardiac_uq.prior.BiLaplacianPrior (mult)
    m0          : prior mean (array)
    solve_forward(u): solves residual = 0 for u from the current u and m
    facet_tags  : passed to HessianOperator
    """

    def __init__(self, residual, misfit, u, m, bcs, prior, m0, solve_forward, facet_tags):
        self.residual, self.misfit = residual, misfit
        self.u, self.m, self.prior = u, m, prior
        self.m0 = np.asarray(m0, dtype=float)
        self.solve_forward = solve_forward
        self.facet_tags = facet_tags
        V, Va = u.function_space, m.function_space
        self.V, self.Va, self.domain = V, Va, V.mesh

        self._misfit_c = fem.form(misfit)
        self.lmbda = fem.Function(V)
        du, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        self._adj_problem = LinearProblem(ufl.adjoint(ufl.derivative(residual, u, du)),
                                          -ufl.derivative(misfit, u, v),
                                          bcs=bcs, petsc_options=ADJOINT_LU)
        # Phi has no explicit m-dependence: dPhi/dm = <lambda, d residual/dm>
        self._dRdm_c = fem.form(ufl.action(
            ufl.adjoint(ufl.derivative(residual, m, ufl.TrialFunction(Va))), self.lmbda))
        self._grad_misfit = fem.Function(Va)
        self.reset()

    def reset(self):
        self.x = None
        self.J = self.Jd = self.Jp = None
        self.g = None
        self.n_forward = 0
        self.n_hessvec = 0

    def _update(self, x):
        # exact equality (np.allclose would return stale values for small steps)
        if self.x is not None and np.array_equal(x, self.x):
            return
        self.x = None
        self.m.x.array[:] = x
        self.m.x.scatter_forward()
        self.u.x.array[:] = 0.0
        self.solve_forward(self.u)
        self.n_forward += 1
        self.Jd = fem.assemble_scalar(self._misfit_c)

        lam = self._adj_problem.solve()
        self.lmbda.x.array[:] = lam.x.array
        self.lmbda.x.scatter_forward()
        self._grad_misfit.x.array[:] = 0.0
        fem.assemble_vector(self._grad_misfit.x.array, self._dRdm_c)

        dm = x - self.m0
        Hp_dm = self.prior.mult(dm)
        self.Jp = 0.5 * float(dm @ Hp_dm)
        self.J = self.Jd + self.Jp
        self.g = self._grad_misfit.x.array.copy() + Hp_dm
        self.x = x.copy()

    def eval_J(self, x):
        self._update(x)
        return self.J

    def eval_grad(self, x):
        self._update(x)
        return self.g.copy()

    def misfit_hessian(self):
        """Data-misfit Hessian at the last point (u, m, lambda consistent with it)."""
        return HessianOperator(self.residual, self.misfit, self.u, self.m, self.lmbda,
                               self.V, self.Va, self.facet_tags, self.domain)

    def build_hop(self):
        # Newton-CG calls this right after eval_J/eval_grad at the current x
        return FullHessian(self.misfit_hessian(), self.prior, self)
