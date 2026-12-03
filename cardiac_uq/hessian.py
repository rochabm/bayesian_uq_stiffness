"""Reduced Hessian-vector product of the data misfit, by incremental forward and
adjoint solves (no hIPPYlib), at the current state u, parameter m and adjoint lambda.

    Hop = HessianOperator(residual, Phi, uh, m_fun, lmbda, V, Va, facet_tags, domain)
    Hdm = Hop.mult(dm)

With G(u, m) = <lambda, F(u, m)> (the residual with the test function replaced by
the adjoint), for a direction dm:

  1. incremental forward:  F_u[du_hat, v] = -F_m[dm, v]
  2. incremental adjoint:  F_u^T[dlam_hat, w] = -(J_uu[du_hat, w] + J_um[dm, w]
                                                  + G_uu[du_hat, w] + G_um[dm, w])
  3. H dm = F_m^T[dlam_hat] + J_mm[dm] + G_mm[dm] + G_um^T[du_hat] + J_um^T[du_hat]

Both linear solves use MUMPS with the tangent matrix assembled once per operator
(homogeneous Dirichlet condition on the base, facet marker 5).
Used by cardiac_uq.objective (MAPObjective.misfit_hessian / build_hop).
"""

import numpy as np
import ufl
import dolfinx
import dolfinx.fem.petsc  # noqa: F401
from dolfinx import fem, default_scalar_type
import petsc4py.PETSc as PETSc


def safe_adjoint(form):
    """
    Wraps ufl.adjoint(form), guarding against forms that UFL has
    symbolically simplified to zero (see safe_action docstring for
    why these arise here). Returns 0 in that case.

    NOTE: checking len(form.arguments()) == 0 is NOT a reliable
    predictor of whether ufl.adjoint/ufl.action will fail -- in
    practice, a Form can report non-empty .arguments() at the
    aggregate level while still failing inside UFL's internal
    transformation (e.g. when it is a sum of integrals where the
    surviving argument structure differs across integrals, or when
    coefficients evaluate to an exact Zero after differentiation).
    We therefore just attempt the operation and catch the specific
    failure mode instead of trying to predict it in advance.
    """
    if form is None or form == 0:
        return 0
    if len(form.integrals()) == 0:
        return 0
    try:
        return ufl.adjoint(form)
    except (IndexError, ValueError):
        return 0


def safe_action(form, coefficient):
    """
    Wraps ufl.action(form, coefficient), guarding against forms that
    UFL has symbolically simplified to zero.

    Some cross second-derivative terms (e.g. d^2 J / du dC) are
    GENUINELY ZERO when the cost functional has no term that mixes u
    and C directly (as is the case here: Jdata depends on u only,
    Jsmooth depends on C only -- they only couple through the PDE
    residual Fun, not through J itself).

    NOTE: checking len(form.arguments()) == 0 is NOT sufficient to
    predict this -- a Form can still fail inside
    compute_form_action()'s internal logic even when .arguments()
    reports a non-empty tuple at the aggregate (sum-of-integrals)
    level. We therefore both check for the trivial empty-integrals
    case AND wrap the actual call in try/except as a robust fallback.
    """
    if form is None or form == 0:
        return 0
    if len(form.integrals()) == 0:
        return 0
    try:
        return ufl.action(form, coefficient)
    except (IndexError, ValueError):
        return 0


# =============================================================================
# Hessian operator: builds all forms once, applies H*dm many times
# =============================================================================

class HessianOperator:
    def __init__(self, Fun, Jfunctional, uh, CC, lmbda,
                 V, Va, facet_tags, domain, base_marker=5):
        """
        Parameters
        ----------
        Fun, Jfunctional : UFL forms already defined in the objective, evaluated
                            AT THE MAP POINT (uh.x.array = u*, CC.x.array = C*)
        uh, CC           : dolfinx Functions holding the MAP point state/parameter
        lmbda            : dolfinx Function holding the adjoint solution at the MAP point
        V, Va            : state and parameter function spaces
        facet_tags       : geo.ffun (for rebuilding homogeneous BCs)
        domain           : the mesh
        """
        self.uh, self.CC, self.lmbda = uh, CC, lmbda
        self.V, self.Va = V, Va
        self.domain = domain

        # ------------------------------------------------------------
        # homogeneous BCs for incremental (perturbation) problems
        # ------------------------------------------------------------
        u_bc0 = np.array((0,) * domain.geometry.dim, dtype=default_scalar_type)
        base_dofs = fem.locate_dofs_topological(V, facet_tags.dim, facet_tags.find(base_marker))
        self.bcs0 = [fem.dirichletbc(u_bc0, base_dofs, V)]

        # ------------------------------------------------------------
        # symbolic trial/test functions for each block
        # (declared fresh here to avoid UFL symbol collisions with
        # the objective's module-level `du`, `v`)
        # ------------------------------------------------------------
        q        = ufl.TrialFunction(Va)   # direction in parameter space
        dq       = ufl.TestFunction(Va)
        du_trial = ufl.TrialFunction(V)    # incremental state (delta_u_hat)
        du_test  = ufl.TestFunction(V)

        self.q, self.dq = q, dq
        self.du_trial, self.du_test = du_trial, du_test

        # ------------------------------------------------------------
        # F_u : tangent operator -- bilinear form (du_trial, du_test)
        # ------------------------------------------------------------
        F_u = ufl.derivative(Fun, uh, du_trial)

        # ------------------------------------------------------------
        # F_m as a BILINEAR form (q, du_test): derivative of the
        # residual wrt the parameter. The incremental forward RHS for
        # a specific direction dm is obtained via ufl.action(F_m_bilinear, dm_fun).
        # ------------------------------------------------------------
        F_m_bilinear = ufl.derivative(Fun, CC, q)

        # ------------------------------------------------------------
        # G(u, m) = <lambda*, F(u, m)>  (valid since Fun is linear in
        # its test function -- substitute v -> lambda*)
        # ------------------------------------------------------------
        v_symbol = Fun.arguments()[0]  # the test function used inside Fun
        G = ufl.replace(Fun, {v_symbol: lmbda})

        G_u  = ufl.derivative(G, uh, du_test)
        G_uu = ufl.derivative(G_u, uh, du_trial)   # bilinear (du_trial, du_test)
        G_um = ufl.derivative(G_u, CC, q)          # bilinear (q, du_test)

        G_m  = ufl.derivative(G, CC, dq)
        G_mu = ufl.derivative(G_m, uh, du_trial)   # bilinear (du_trial, dq)
        G_mm = ufl.derivative(G_m, CC, q)          # bilinear (q, dq)

        # ------------------------------------------------------------
        # second derivatives of the cost functional
        # ------------------------------------------------------------
        J_u  = ufl.derivative(Jfunctional, uh, du_test)
        J_uu = ufl.derivative(J_u, uh, du_trial)   # bilinear (du_trial, du_test)
        J_um = ufl.derivative(J_u, CC, q)          # bilinear (q, du_test)

        J_m  = ufl.derivative(Jfunctional, CC, dq)
        J_mu = ufl.derivative(J_m, uh, du_trial)   # bilinear (du_trial, dq)
        J_mm = ufl.derivative(J_m, CC, q)          # bilinear (q, dq)

        # ------------------------------------------------------------
        # store all UFL forms (kept symbolic; compiled lazily where
        # needed, since some require `action` with a concrete dm first)
        # ------------------------------------------------------------
        self.F_u          = F_u
        self.F_m_bilinear = F_m_bilinear
        self.F_u_adjoint  = ufl.adjoint(F_u)

        self.G_uu, self.G_um, self.G_mu, self.G_mm = G_uu, G_um, G_mu, G_mm
        self.J_uu, self.J_um, self.J_mu, self.J_mm = J_uu, J_um, J_mu, J_mm

        # ------------------------------------------------------------
        # assemble the two state-space operators that do NOT depend
        # on the direction dm (reused for every Hessian apply)
        # ------------------------------------------------------------
        self._A_fwd = fem.petsc.assemble_matrix(fem.form(self.F_u), bcs=self.bcs0)
        self._A_fwd.assemble()

        self._A_adj = fem.petsc.assemble_matrix(fem.form(self.F_u_adjoint), bcs=self.bcs0)
        self._A_adj.assemble()

        self._ksp_fwd = PETSc.KSP().create(domain.comm)
        self._ksp_fwd.setOperators(self._A_fwd)
        self._ksp_fwd.setType("preonly")
        self._ksp_fwd.getPC().setType("lu")
        self._ksp_fwd.getPC().setFactorSolverType("mumps")

        self._ksp_adj = PETSc.KSP().create(domain.comm)
        self._ksp_adj.setOperators(self._A_adj)
        self._ksp_adj.setType("preonly")
        self._ksp_adj.getPC().setType("lu")
        self._ksp_adj.getPC().setFactorSolverType("mumps")

        # scratch Functions (avoid reallocating every call)
        self._dm_fun   = fem.Function(Va)
        self._du_hat   = fem.Function(V)
        self._dlam_hat = fem.Function(V)
        self._Hdm      = fem.Function(Va)

        self.ndofs_m = len(CC.x.array)

    # -----------------------------------------------------------------
    # H * dm  (the core operation; called many times by the eigensolver)
    # -----------------------------------------------------------------
    def mult(self, dm_array: np.ndarray) -> np.ndarray:
        self._dm_fun.x.array[:] = dm_array
        self._dm_fun.x.scatter_forward()

        # ---------------------------------------------------------
        # STEP 1: incremental forward solve
        #     F_u[du_hat, v] = - F_m[dm, v]   for all v
        # ---------------------------------------------------------
        rhs_fwd_term = safe_action(self.F_m_bilinear, self._dm_fun)
        if rhs_fwd_term == 0:
            # F does not depend on the parameter at all (shouldn't
            # happen physically here, but guard anyway)
            self._du_hat.x.array[:] = 0.0
        else:
            rhs_fwd_ufl = -rhs_fwd_term
            b_fwd = fem.petsc.assemble_vector(fem.form(rhs_fwd_ufl))
            fem.petsc.apply_lifting(b_fwd, [fem.form(self.F_u)], [self.bcs0])
            b_fwd.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            fem.petsc.set_bc(b_fwd, self.bcs0)

            self._ksp_fwd.solve(b_fwd, self._du_hat.x.petsc_vec)
            self._du_hat.x.scatter_forward()
            b_fwd.destroy()

        # ---------------------------------------------------------
        # STEP 2: incremental adjoint solve
        #     F_u_adjoint[dlambda_hat, du_test] =
        #         -( J_uu[du_hat,.] + J_um[dm,.] + G_uu[du_hat,.] + G_um[dm,.] )
        #
        # NOTE: some of these four terms may be symbolically zero
        # (e.g. J_um here, since Jdata depends only on u and Jsmooth
        # only on C -- there is no direct u-C coupling in J itself,
        # only through the PDE residual). safe_action() returns the
        # python int 0 for those; we filter them out before summing,
        # since UFL forms cannot be added to a bare 0 directly inside
        # fem.form().
        # ---------------------------------------------------------
        adj_terms = [
            safe_action(self.J_uu, self._du_hat),
            safe_action(self.J_um, self._dm_fun),
            safe_action(self.G_uu, self._du_hat),
            safe_action(self.G_um, self._dm_fun),
        ]
        adj_terms = [t for t in adj_terms if t != 0]

        if len(adj_terms) == 0:
            self._dlam_hat.x.array[:] = 0.0
        else:
            rhs_adj_ufl = -sum(adj_terms)
            b_adj = fem.petsc.assemble_vector(fem.form(rhs_adj_ufl))
            fem.petsc.apply_lifting(b_adj, [fem.form(self.F_u_adjoint)], [self.bcs0])
            b_adj.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            fem.petsc.set_bc(b_adj, self.bcs0)

            self._ksp_adj.solve(b_adj, self._dlam_hat.x.petsc_vec)
            self._dlam_hat.x.scatter_forward()
            b_adj.destroy()

        # ---------------------------------------------------------
        # STEP 3: assemble H*dm (linear form over Va's test function)
        #
        # CORRECTED FORMULA. The standard reduced-Hessian action for
        # a PDE-constrained problem is:
        #
        #   H*dm = F_m^T[dlambda_hat]      <- incremental adjoint feeds
        #                                     back through F_m (NOT G_mu!)
        #          + J_mm[dm,.]
        #          + G_mm[dm,.]            <- second derivative of
        #                                     <lambda*, F> wrt m only
        #          + G_um[du_hat,.]        <- mixed term, lambda* fixed,
        #                                     contracted with du_hat
        #          + J_um[du_hat,.]        <- mixed cost term (zero here)
        #
        # PREVIOUS BUG: this code used G_mu[du_hat] (derivative of
        # <lambda*, F> wrt (m,u), contracted with du_hat) and never
        # used dlam_hat at all -- but dlam_hat is exactly what should
        # feed back through F_m here. G_mu and "F_m^T[dlambda_hat]"
        # are NOT the same term: G_mu uses the FIXED adjoint lambda*,
        # while the correct term uses the INCREMENTAL adjoint
        # dlambda_hat (the whole point of solving for it in STEP 2).
        # ---------------------------------------------------------

        # F_m^T[dlambda_hat]: action of F_m_bilinear's adjoint on the
        # incremental adjoint solution (this is the term that makes
        # dlam_hat actually matter)
        F_m_adj = safe_adjoint(self.F_m_bilinear)
        Fm_term = safe_action(F_m_adj, self._dlam_hat) if F_m_adj != 0 else 0

        # G_um[du_hat,.]: mixed term with lambda* FIXED, contracted
        # with the incremental STATE du_hat (not the incremental
        # adjoint) -- this one was already structurally correct
        # before, just re-derived here with the right justification
        Gum_adj = safe_adjoint(self.G_um)
        Gum_term = safe_action(Gum_adj, self._du_hat) if Gum_adj != 0 else 0

        hdm_terms = [
            Fm_term,
            safe_action(self.J_mm, self._dm_fun),
            safe_action(self.G_mm, self._dm_fun),
            Gum_term,
            safe_action(self.J_um, self._du_hat) if len(self.J_um.arguments()) > 0 else 0,
        ]
        hdm_terms = [t for t in hdm_terms if t != 0]

        self._Hdm.x.array[:] = 0.0
        if len(hdm_terms) > 0:
            Hdm_ufl = sum(hdm_terms)
            fem.petsc.assemble_vector(self._Hdm.x.petsc_vec, fem.form(Hdm_ufl))
            self._Hdm.x.scatter_forward()

        return self._Hdm.x.array.copy()

    def __del__(self):
        try:
            self._A_fwd.destroy()
            self._A_adj.destroy()
        except Exception:
            pass
