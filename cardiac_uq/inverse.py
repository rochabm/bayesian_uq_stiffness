"""Set-up of the inverse problem in m = log C, for any geometry.

    prob = build_problem(geo, settings)          # spaces, points, model, likelihood, prior, objective
    Fd_clean, CC, m_true = synthetic_data(prob, case, settings)
    info = prob.observe(Fd_clean)                # noise + likelihood std + data

`settings` is any object with the attributes below (the drivers pass their argparse
namespace, whose defaults come from configs/*.json):

  points       num_nodes, min_dist           farthest-point sampling over the P1 dofs, seed 42
  forward      load, kappa, load_steps, newton_maxit, linear_solver ("lu" | "mumps"),
               step_cutting, min_dlam, verbose_forward
  data         data_linear_solver ("default" | "mumps"), truth_space, c_healthy,
               fibrosis_factor, stress
  likelihood   noise_std, misfit_weight, data_noise, data_noise_seed, match_noise_std
  prior        gamma, delta, order, prior_fiber_ratio, C0, C_bounds

The data are generated and inverted at the same measurement points (checked).
Serial only.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ufl
from dolfinx import fem

from cardiac_uq.geometry import fixed_base_bc
from cardiac_uq.model import PassiveFilling, newton_solver, solve_load_path
from cardiac_uq.objective import MAPObjective
from cardiac_uq.observations import (PointObservations, add_noise, check_dof_geometry_order,
                                     likelihood_std)
from cardiac_uq.prior import BiLaplacianPrior, fiber_aligned_theta
from cardiac_uq.synthetic import generate_data
from cardiac_uq.truth import true_stiffness
from cardiac_uq.utils import save_selected_nodes, select_distributed_nodes


def select_points(V, domain, n_points, min_dist, seed=42):
    """Measurement points: farthest-point sampling over the P1 dof coordinates."""
    dim = domain.geometry.dim
    dof_coords = V.tabulate_dof_coordinates().reshape(-1, dim)
    dofs, coords = select_distributed_nodes(dof_coords, N=n_points, min_dist=min_dist,
                                            seed=seed)
    dofs = np.asarray(dofs, dtype=np.int64)
    save_selected_nodes(coords, dofs)
    # the measurement cells are found through the geometry dofmap, so the selected
    # P1 dof indices must also be geometry node indices (same ordering)
    check_dof_geometry_order(V, domain, dofs)
    return dofs, coords


def build_problem(geo, s):
    domain = geo.mesh
    dim = domain.geometry.dim
    V = fem.functionspace(domain, ("Lagrange", 1, (dim,)))
    Va = fem.functionspace(domain, ("Lagrange", 1))
    uh = fem.Function(V)
    bcs = fixed_base_bc(V, geo)
    dofs, coords = select_points(V, domain, s.num_nodes, s.min_dist)

    m_fun = fem.Function(Va, name="m")          # the parameter: m = log C
    model = PassiveFilling(uh, (geo.f0, geo.s0, geo.n0), ufl.exp(m_fun), s.kappa,
                           geo.ffun, geo.endo_marker)

    def solve_forward(u_func):
        solver = newton_solver(model.residual, u_func, bcs, max_it=s.newton_maxit,
                               linear_solver=s.linear_solver)
        solve_load_path(solver, u_func, model.p_endo, s.load, s.load_steps,
                        step_cutting=s.step_cutting, min_dlam=s.min_dlam,
                        on_step=(lambda step, load: print(f"  load step {step}: "
                                                          f"p_endo = {load:.3f}"))
                        if s.verbose_forward else None)

    obs = PointObservations(domain, dofs, model.dx, noise_std=s.noise_std,
                            weight=s.misfit_weight)
    Phi = obs.misfit(model.F)

    theta = fiber_aligned_theta(geo.f0, s.prior_fiber_ratio)
    prior = BiLaplacianPrior(Va, s.gamma, s.delta, model.dx, domain, theta=theta,
                             order=s.order)
    M0 = float(np.log(s.C0))
    m0_vec = np.full(prior.ndofs, M0)
    obj = MAPObjective(model.residual, Phi, uh, m_fun, bcs, prior, m0_vec, solve_forward,
                       geo.ffun)
    bounds = (np.log(s.C_bounds[0]), np.log(s.C_bounds[1]))

    prob = SimpleNamespace(geo=geo, domain=domain, V=V, Va=Va, uh=uh, m_fun=m_fun, bcs=bcs,
                           dofs=dofs, coords=coords, n_points=len(dofs), model=model,
                           solve_forward=solve_forward, obs=obs, prior=prior, M0=M0,
                           m0_vec=m0_vec, obj=obj, bounds=bounds)

    def observe(Fd_clean):
        """Add the data noise, set the likelihood std and the data."""
        Fd_obs, sigma_data, F_scale = add_noise(Fd_clean, s.data_noise, s.data_noise_seed)
        sigma_lik = likelihood_std(sigma_data, s.noise_std, s.match_noise_std)
        obs.set_noise_std(sigma_lik)
        obs.set_data(Fd_obs)
        print(f"  data noise: {100 * s.data_noise:g}% of RMS(Fd-I) = {F_scale:.4e} "
              f"-> std {sigma_data:.4e}   (likelihood std = {sigma_lik:.4e})")
        return dict(level=s.data_noise, seed=s.data_noise_seed, F_scale_rms=F_scale,
                    sigma_data=sigma_data, noise_std_likelihood=sigma_lik,
                    Fd_obs=Fd_obs)

    prob.observe = observe
    return prob


def synthetic_data(prob, case, s, output_dir):
    """Clean F at the measurement points for the true field `case`.

    Returns Fd_clean (N, 3, 3), the true field CC as generated (P1 or DG0) and
    m_true = log C_true on the P1 parameter space (nodal average for a DG0 truth).
    The forward files go to $OUTPUT_DIR, or <output_dir>/forward if it is not set.
    """
    geo = prob.geo
    os.environ.setdefault("OUTPUT_DIR", str(Path(output_dir) / "forward"))
    CC = true_stiffness(geo, case, space=s.truth_space, c_healthy=s.c_healthy,
                        fibrosis_factor=s.fibrosis_factor)
    print(f"True parameter case: {case} ({s.truth_space})")
    u_mat, Fd, CC = generate_data(
        geo, CC, n_points=s.num_nodes, target_load=s.load, kappa=s.kappa,
        load_steps=s.load_steps, min_dist=s.min_dist,
        linear_solver=None if s.data_linear_solver == "default" else s.data_linear_solver,
        max_it=s.newton_maxit, step_cutting=s.step_cutting, min_dlam=s.min_dlam,
        stress=s.stress)
    Fd_clean = np.asarray(Fd, dtype=float)
    if Fd_clean.shape[0] != prob.n_points:
        raise RuntimeError(f"the data generation returned {Fd_clean.shape[0]} F samples for "
                           f"{prob.n_points} measurement points -- the selections differ.")
    C_P1 = CC if s.truth_space == "P1" else true_stiffness(
        geo, case, space="P1", c_healthy=s.c_healthy, fibrosis_factor=s.fibrosis_factor)
    C_true = C_P1.x.array.copy()
    if np.any(C_true <= 0):
        raise RuntimeError("ground-truth C has non-positive values; log C undefined")
    return Fd_clean, CC, np.log(C_true)
