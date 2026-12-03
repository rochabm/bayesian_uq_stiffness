"""Passive filling of the left ventricle: constitutive law, residual, forward solve.

Transversely isotropic Holzapfel-Ogden passive law (Fung type) on the isochoric
Green-Lagrange strain plus a volumetric penalty,

    W = C/2 (exp(Q) - 1) + kappa (J ln J - J + 1),
    Q = bf E_ff^2 + bt (E_ss^2 + E_nn^2 + E_sn^2 + E_ns^2)
          + bfs (E_fs^2 + E_sf^2 + E_fn^2 + E_nf^2),

with endocardial pressure p_endo (a follower load) and the base fixed. The
stiffness C is any UFL expression: exp(m) for the inverse problems (m = ln C),
or the true field C itself when the synthetic data are generated.

The forward solve is incremental in the load: fixed steps, or, with
step_cutting=True, steps halved after a failed Newton solve (patient mesh).
"""

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver

# material parameters of the exponent Q (dimensionless)
HO_B = dict(bf=6.6, bt=4.0, bfs=2.6)


class PassiveFilling:
    """Residual of the passive-filling problem for the displacement u.

    u          : fem.Function on a vector P1 space (the state)
    fibers     : (f0, s0, n0) fibre, sheet and sheet-normal fields
    stiffness  : UFL expression for C [kPa]
    kappa      : bulk penalty [kPa]
    facet_tags : facet markers; the pressure acts on facets marked endo_marker

    Attributes: I, F, J (ufl.variable's), Q, energy, P (1st Piola-Kirchhoff),
    p_endo (fem.Constant, the current pressure), dx, ds, v, du, residual.
    """

    def __init__(self, u, fibers, stiffness, kappa, facet_tags, endo_marker,
                 quadrature_degree=4, b=HO_B):
        V = u.function_space
        domain = V.mesh
        dim = domain.geometry.dim
        self.u = u
        self.v = ufl.TestFunction(V)
        self.du = ufl.TrialFunction(V)
        self.kappa = fem.Constant(domain, default_scalar_type(kappa))

        self.I = ufl.variable(ufl.Identity(dim))
        self.F = ufl.variable(self.I + ufl.grad(u))
        self.J = ufl.variable(ufl.det(self.F))
        I, F, J = self.I, self.F, self.J

        bf, bt, bfs = (default_scalar_type(b[k]) for k in ("bf", "bt", "bfs"))
        Es = 0.5 * (J ** (-2 / 3) * F.T * F - I)
        E = [[ufl.inner(Es * a, c) for c in fibers] for a in fibers]
        self.Q = (bf * E[0][0] ** 2
                  + bt * (E[1][1] ** 2 + E[2][2] ** 2 + E[1][2] ** 2 + E[2][1] ** 2)
                  + bfs * (E[0][1] ** 2 + E[1][0] ** 2 + E[0][2] ** 2 + E[2][0] ** 2))
        self.energy = (stiffness / 2.0 * (ufl.exp(self.Q) - 1)
                       + self.kappa * (J * ufl.ln(J) - J + 1))
        self.P = ufl.diff(self.energy, F)

        self.p_endo = fem.Constant(domain, default_scalar_type(0.0))
        metadata = {"quadrature_degree": quadrature_degree}
        self.dx = ufl.Measure("dx", domain=domain, metadata=metadata)
        self.ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags, metadata=metadata)
        N = ufl.FacetNormal(domain)
        self.residual = (ufl.inner(self.P, ufl.grad(self.v)) * self.dx
                         - self.p_endo * ufl.inner(self.v, J * ufl.transpose(ufl.inv(F)) * N)
                         * self.ds(endo_marker))


def newton_solver(residual, u, bcs, atol=1e-8, rtol=1e-8, max_it=None, linear_solver="lu"):
    """dolfinx NewtonSolver for residual(u) = 0.

    linear_solver: "lu" (PETSc LU), "mumps" (LU with MUMPS), or None to keep the
    PETSc defaults (as the ellipsoid data generation did). max_it=None keeps the
    dolfinx default (50).
    """
    solver = NewtonSolver(u.function_space.mesh.comm, NonlinearProblem(residual, u, bcs))
    solver.atol = atol
    solver.rtol = rtol
    if max_it is not None:
        solver.max_it = max_it
    if linear_solver is not None:
        ksp = solver.krylov_solver
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        if linear_solver == "mumps":
            ksp.getPC().setFactorSolverType("mumps")
        elif linear_solver != "lu":
            raise ValueError(f"unknown linear solver {linear_solver!r}")
    return solver


def solve_load_path(solver, u, p_load, target, n_steps, include_zero=False,
                    step_cutting=False, min_dlam=1e-4, on_step=None, on_cut=None):
    """Ramp the pressure p_load from 0 to target in n_steps equal increments.

    The load levels are np.linspace(0, target, n_steps + 1)[1:] (fixed steps) or the
    load factors np.linspace(0, 1, n_steps + 1)[1:] (step cutting); include_zero=True
    uses n_steps levels starting at 0 instead (as the forward scripts did).

    step_cutting: after a failed Newton solve, restore u and halve the increment;
    raise once it falls below min_dlam (load factor). Without it, a failed solve raises.
    on_step(step, load) is called after each level; on_cut(dlam) after each cut.
    """
    if not step_cutting:
        loads = (np.linspace(0, target, n_steps) if include_zero
                 else np.linspace(0, target, n_steps + 1)[1:])
        for step, load in enumerate(loads):
            p_load.value = load
            its, converged = solver.solve(u)
            if not converged:
                raise RuntimeError(f"forward Newton failed at load step {step}")
            if on_step is not None:
                on_step(step, load)
        return

    lam_targets = (np.linspace(0.0, 1.0, n_steps) if include_zero
                   else np.linspace(0.0, 1.0, n_steps + 1)[1:])
    lam = 0.0
    for step, lam_target in enumerate(lam_targets):
        dlam = lam_target - lam
        while lam < lam_target - 1e-12:
            dlam = min(dlam, lam_target - lam)
            u_prev = u.x.array.copy()
            p_load.value = (lam + dlam) * target
            try:
                its, converged = solver.solve(u)
            except RuntimeError:
                converged = False
            if converged:
                lam += dlam
                u.x.scatter_forward()
            else:
                u.x.array[:] = u_prev
                u.x.scatter_forward()
                dlam *= 0.5
                if on_cut is not None:
                    on_cut(dlam)
                if dlam < min_dlam:
                    raise RuntimeError(f"forward Newton failed at load factor {lam:.4f}")
        if on_step is not None:
            on_step(step, lam * target)
