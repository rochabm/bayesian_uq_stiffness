"""Synthetic data: forward solve for a true stiffness field, F at measurement points.

    CC = true_stiffness(geo, "inclusion")
    u_mat, Fd, CC = generate_data(geo, CC, n_points=64, target_load=-10.0)

Works for any geometry from cardiac_uq.geometry. The measurement points are
picked by farthest-point sampling over the P1 dof coordinates (min_dist, seed 42);
the inverse scripts must select the same points.

Outputs (in $OUTPUT_DIR, default "."): fiber.xdmf (mesh, facet tags, fibres,
tissue labels if any, C), forward_u_steps.xdmf (u at every load level),
forward_final.xdmf (final u and C), the selected nodes, and stress.xdmf /
stress_by_tissue.csv if stress=True.
"""

import os
from pathlib import Path

import numpy as np
from dolfinx import fem
from dolfinx.io import XDMFFile

from cardiac_uq.geometry import fixed_base_bc
from cardiac_uq.model import PassiveFilling, newton_solver, solve_load_path
from cardiac_uq.utils import (compute_Fh, save_results_xdmf, save_selected_nodes,
                           select_distributed_nodes)


def generate_data(geo, CC, n_points=32, target_load=-3.0, kappa=1e2, load_steps=10,
                  min_dist=4.0, linear_solver=None, max_it=None, step_cutting=False,
                  min_dlam=1e-4, stress=False, print_points=False):
    """Returns u_mat (N, 3) and Fd (N, 3, 3) at the measurement points, and CC.

    The load goes from 0 to target_load in load_steps levels (the first one at 0).
    linear_solver / max_it / step_cutting: see cardiac_uq.model. The ellipsoid data
    were generated with the PETSc default linear solver and fixed steps; the patient
    data with MUMPS (max_it 30) and step cutting.
    """
    comm = geo.mesh.comm
    rank0 = comm.rank == 0
    if rank0:
        print("\nsolving forward problem to generate synthetic data")
        print(geo.markers)
    output_dir = Path(os.environ.get("OUTPUT_DIR", "."))
    output_dir.mkdir(parents=True, exist_ok=True)

    domain = geo.mesh
    dim = domain.geometry.dim
    with XDMFFile(comm, str(output_dir / "fiber.xdmf"), "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_meshtags(geo.ffun, domain.geometry)
        xdmf.write_function(geo.f0)
        if geo.tissue is not None:
            xdmf.write_function(geo.tissue)
        xdmf.write_function(CC)

    V = fem.functionspace(domain, ("Lagrange", 1, (dim,)))
    u = fem.Function(V)
    bcs = fixed_base_bc(V, geo)

    # ---- measurement points ------------------------------------------------
    dof_coords = V.tabulate_dof_coordinates().reshape(-1, dim)
    selected_dofs, selected_coords = select_distributed_nodes(
        dof_coords, N=n_points, min_dist=min_dist, seed=42)
    Npoints = len(selected_dofs)
    if rank0:
        print(f"Número de nodes: {Npoints}")
        if print_points:
            print("Coordenadas nodes selecionados:")
            print(selected_coords)
    save_selected_nodes(selected_coords, selected_dofs)

    # ---- forward solve, u written at every load level -------------------------
    model = PassiveFilling(u, (geo.f0, geo.s0, geo.n0), CC, kappa, geo.ffun, geo.endo_marker)
    solver = newton_solver(model.residual, u, bcs, max_it=max_it, linear_solver=linear_solver)

    xdmf = XDMFFile(comm, str(output_dir / "forward_u_steps.xdmf"), "w")
    xdmf.write_mesh(domain)
    u_out = fem.Function(V)
    u_out.name = "u"

    def write_step(step, load):
        if step_cutting and rank0:
            print(f"step {step}: p_endo = {load:.3f}")
        u_out.interpolate(u)
        xdmf.write_function(u_out, step)

    def report_cut(dlam):
        if rank0:
            print(f"  Newton failed, cutting step to dlam = {dlam:.2e}")

    solve_load_path(solver, u, model.p_endo, target_load, load_steps, include_zero=True,
                    step_cutting=step_cutting, min_dlam=min_dlam, on_step=write_step,
                    on_cut=report_cut)
    xdmf.close()
    u.x.scatter_forward()

    if stress:
        from cardiac_uq.stress import compute_stress
        compute_stress(geo, model.F, model.J, model.P, model.I, output_dir)

    # ---- data at the measurement points --------------------------------------
    save_results_xdmf(domain, {"displacement": u, "parameter": CC},
                      filename=str(output_dir / "forward_final.xdmf"))
    u_values = u.x.array.reshape(-1, dim)
    u_mat = np.zeros((Npoints, 3))
    for j, dof in enumerate(selected_dofs):
        u_mat[j, :] = u_values[dof, :]
    Fd = compute_Fh(domain, u, selected_dofs)

    if rank0:
        print(f"max |u| (rank 0) = {np.linalg.norm(u_values, axis=1).max():.3f}")
        print("end of synthetic data generation")
    return u_mat, Fd, CC
