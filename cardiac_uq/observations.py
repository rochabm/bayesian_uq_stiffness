"""Point observations of the deformation gradient and the Gaussian likelihood.

The data are F_d,j = F(x_j) at N measurement nodes x_j. F = I + grad(u) is
constant on each P1 cell, so each node is represented by the first cell that
contains it, and the misfit

    Phi(u) = 1/(2 sigma^2) sum_j ||F_j - F_d,j||_F^2

is written as one integral with a DG0 weight w = 1/|K_j| on the measurement
cells (zero elsewhere):  Phi = 1/2 * noise_prec * int w ||F - F_d||^2 dx.

Serial only (cells are looked up in the local part of the mesh).
"""

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem


def check_dof_geometry_order(V, domain, nodes):
    """Raise if the P1 dof indices `nodes` are not also geometry node indices.

    The measurement cells are found through the geometry dofmap, so points selected
    from V.tabulate_dof_coordinates() must have the same index in domain.geometry.x.
    """
    dim = domain.geometry.dim
    dof_coords = V.tabulate_dof_coordinates().reshape(-1, dim)
    nodes = np.asarray(nodes, dtype=np.int64)
    if not np.allclose(dof_coords[nodes], domain.geometry.x[nodes, :dim]):
        raise RuntimeError("P1 dof ordering differs from the geometry node ordering: the data "
                           "would be compared in the wrong cells.")


def node_cells(domain, nodes):
    """First local cell containing each geometry node; raises if two nodes share a cell."""
    node_to_cells = {}
    for cell_id in range(domain.topology.index_map(domain.topology.dim).size_local):
        for node in domain.geometry.dofmap[cell_id]:
            node_to_cells.setdefault(int(node), []).append(cell_id)
    cells = [node_to_cells[int(d)][0] for d in nodes]
    # two sensors in one cell would overwrite each other's data and Phi would
    # silently lose terms (possible for large --num-nodes)
    n_dup = len(cells) - len(set(cells))
    if n_dup:
        raise RuntimeError(f"{n_dup} of {len(cells)} measurement points share a cell with "
                           "another point; reduce --num-nodes.")
    return cells


def add_noise(Fd_clean, level, seed):
    """Additive Gaussian noise of std level * RMS(Fd - I).

    Returns (Fd_obs, sigma_data, F_scale). Draws exactly one standard normal array
    of Fd_clean's shape from default_rng(seed), as the scripts always did.
    """
    Fd_clean = np.asarray(Fd_clean, dtype=float)
    dim = Fd_clean.shape[-1]
    F_scale = float(np.sqrt(np.mean((Fd_clean - np.eye(dim)) ** 2)))
    sigma_data = level * F_scale
    eps = np.random.default_rng(seed).standard_normal(Fd_clean.shape)
    return Fd_clean + sigma_data * eps, sigma_data, F_scale


def likelihood_std(sigma_data, noise_std, match_noise_std):
    """Likelihood std: the data-noise std if --match-noise-std (and noise > 0), else noise_std."""
    return sigma_data if (match_noise_std and sigma_data > 0) else noise_std


class PointObservations:
    """Measurement cells, data container F_d (DG0 tensor) and the misfit form.

    domain, dx : mesh and the measure used by the forward problem
    nodes      : geometry node indices of the measurement points
    noise_std  : initial likelihood std (change it with set_noise_std)
    weight     : "pointwise" (1/|K_j|, sum over the points) or "legacy" (1/|Omega|)
    name       : name of the F_d function in output files
    """

    def __init__(self, domain, nodes, dx, noise_std=1.0, weight="pointwise", name="Fd_observed"):
        if weight not in ("pointwise", "legacy"):
            raise ValueError(f"unknown misfit weight {weight!r}")
        dim = domain.geometry.dim
        self.domain = domain
        self.dx = dx
        self.nodes = np.asarray(nodes, dtype=np.int64)
        self.n_points = len(self.nodes)
        self.cells = node_cells(domain, self.nodes)

        self.TT = fem.functionspace(domain, ("DG", 0, (dim, dim)))
        self.W0 = fem.functionspace(domain, ("DG", 0))
        self.Fd = fem.Function(self.TT, name=name)
        self._bs = self.TT.dofmap.bs

        self.volume = fem.assemble_scalar(
            fem.form(fem.Constant(domain, default_scalar_type(1.0)) * dx))
        cell_vol = fem.Function(self.W0)
        fem.assemble_vector(cell_vol.x.array, fem.form(ufl.TestFunction(self.W0) * dx))
        self.indicator = fem.Function(self.W0, name="measurement_indicator")
        self.weight = fem.Function(self.W0)
        for cell in self.cells:
            c = self.W0.dofmap.cell_dofs(cell)
            self.weight.x.array[c] = (1.0 / cell_vol.x.array[c] if weight == "pointwise"
                                      else 1.0 / self.volume)
            self.indicator.x.array[c] = 1.0
        self.weight.x.scatter_forward()
        self.indicator.x.scatter_forward()
        self.cell_volumes = np.array(
            [cell_vol.x.array[self.W0.dofmap.cell_dofs(c)][0] for c in self.cells])

        self.noise_prec = fem.Constant(domain, 1.0 / noise_std ** 2)

    def misfit(self, F):
        """UFL form of Phi for the deformation gradient F."""
        return 0.5 * self.noise_prec * self.weight * ufl.inner(F - self.Fd, F - self.Fd) * self.dx

    def set_noise_std(self, sigma):
        self.noise_prec.value = 1.0 / sigma ** 2

    def set_data(self, Fd_arr):
        """Fd_arr[j] (dim x dim) is the datum of point j."""
        Fd_arr = np.asarray(Fd_arr)
        if Fd_arr.shape[0] != self.n_points:
            raise RuntimeError(f"got {Fd_arr.shape[0]} F samples for {self.n_points} measurement "
                               "points -- the point selection must match.")
        bs = self._bs
        self.Fd.x.array[:] = 0.0
        for j, cell in enumerate(self.cells):
            c = self.TT.dofmap.cell_dofs(cell)[0]
            self.Fd.x.array[c * bs:(c + 1) * bs] = Fd_arr[j].flatten()
        self.Fd.x.scatter_forward()

    def set_data_from_field(self, F_field):
        """Copy a DG0 tensor field (on self.TT) into F_d on the measurement cells."""
        bs = self._bs
        self.Fd.x.array[:] = 0.0
        for cell in self.cells:
            c = self.TT.dofmap.cell_dofs(cell)[0]
            self.Fd.x.array[c * bs:(c + 1) * bs] = F_field.x.array[c * bs:(c + 1) * bs]
        self.Fd.x.scatter_forward()

    def values(self, F_field):
        """F at the measurement points, shape (N, dim, dim), from a DG0 tensor field."""
        bs, dim = self._bs, self.domain.geometry.dim
        out = np.empty((self.n_points, dim, dim))
        for j, cell in enumerate(self.cells):
            c = self.TT.dofmap.cell_dofs(cell)[0]
            out[j] = F_field.x.array[c * bs:(c + 1) * bs].reshape(dim, dim)
        return out
