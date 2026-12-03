"""Helpers shared by the figure scripts (no dolfinx needed).

    get_cmap("fast")                 ParaView's default colour map, or any matplotlib name
    read_case(h5, fields)            mesh and fields from a dolfinx XDMF/HDF5 output
    boundary_faces(tets)             outer surface triangles of a tetrahedral mesh
    crop_white(img)                  trim the white margin of a rendered image
    show_image(ax, img, title)       image panel without axes
    add_colorbar(fig, slot, ...)     vertical colour bar in a gridspec slot
"""

import numpy as np
import matplotlib
from matplotlib import cm, colors
from matplotlib.colors import LinearSegmentedColormap

# ParaView's default colour map "Fast" (K. Moreland; default since ParaView 5.11),
# control points from ParaView's ColorMaps.json preset
FAST = [
    (0.0000, (0.0564, 0.0564, 0.4700)),
    (0.1716, (0.2430, 0.4604, 0.8100)),
    (0.2985, (0.3568, 0.7450, 0.9544)),
    (0.4321, (0.6882, 0.9300, 0.9179)),
    (0.5000, (0.8995, 0.9446, 0.7687)),
    (0.5882, (0.9571, 0.8338, 0.5089)),
    (0.7061, (0.9275, 0.6214, 0.3154)),
    (0.8476, (0.8000, 0.3520, 0.1600)),
    (1.0000, (0.5900, 0.0767, 0.1195)),
]


def get_cmap(name):
    """'fast' (ParaView default) or any matplotlib colormap name."""
    if name.lower() in ("fast", "paraview"):
        return LinearSegmentedColormap.from_list("fast", FAST, N=256)
    return matplotlib.colormaps[name]


def _first_dataset(group):
    """First dataset inside an h5 group (dolfinx stores /Function/<name>/<time>)."""
    import h5py
    for key in group:
        obj = group[key]
        if isinstance(obj, h5py.Dataset):
            return obj[()]
        sub = _first_dataset(obj)
        if sub is not None:
            return sub
    return None


def read_case(h5file, fields, nodal_only=True):
    """(points, tets, {field: values}) from a dolfinx XDMF/HDF5 file.

    nodal_only: require P1 fields (one value per mesh node); False also allows
    cell fields (e.g. the DG0 tissue labels).
    """
    import h5py
    with h5py.File(h5file, "r") as f:
        mesh_grp = f["Mesh"][next(iter(f["Mesh"]))]          # /Mesh/<mesh name>
        pts = mesh_grp["geometry"][()]
        tets = mesh_grp["topology"][()].astype(np.int64)
        vals = {}
        for name in fields:
            if name not in f["Function"]:
                raise KeyError(f"field '{name}' not in {h5file}; available: "
                               f"{list(f['Function'].keys())}")
            v = np.asarray(_first_dataset(f["Function"][name])).reshape(-1)
            if nodal_only and v.size != pts.shape[0]:
                raise ValueError(f"{name}: {v.size} values but {pts.shape[0]} nodes "
                                 "(expected a P1 field on the mesh nodes)")
            vals[name] = v
    return pts, tets, vals


def boundary_faces(tets):
    """Triangles that belong to exactly one tetrahedron (the outer surface)."""
    faces = np.vstack([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]],
                       tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    key = np.sort(faces, axis=1)
    _, idx, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[idx[counts == 1]]


def crop_white(img, pad=6, thr=248):
    """Remove the white margin around a rendered heart."""
    mask = (img < thr).any(axis=2)
    if not mask.any():
        return img
    r, c = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    r0, r1 = max(r[0] - pad, 0), min(r[-1] + pad + 1, img.shape[0])
    c0, c1 = max(c[0] - pad, 0), min(c[-1] + pad + 1, img.shape[1])
    return img[r0:r1, c0:c1]


def show_image(ax, img, title):
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()
    ax.set_title(title, pad=2)


def add_colorbar(fig, slot_spec, clim, cmap, label, frac_w=0.13):
    """Colour bar centred vertically in the gridspec slot (75% of its height)."""
    slot = fig.add_subplot(slot_spec)
    slot.set_axis_off()
    pos = slot.get_position()
    h = pos.height * 0.75
    cax = fig.add_axes([pos.x0 + 0.02 * pos.width, pos.y0 + (pos.height - h) / 2,
                        frac_w * pos.width, h])
    cax.set_zorder(5)
    cb = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(*clim), cmap=cmap), cax=cax)
    cb.set_label(label)
    cb.ax.tick_params(direction="out", length=3, width=0.6, right=True, left=False)
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.8)
    return cb
