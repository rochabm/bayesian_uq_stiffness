"""
plot_posteriors_lv_patient_v2.py
--------------------------------
One row: Ground truth | MAP | Posterior sample 1..N, same camera and colour
scale (C in kPa), from the drivers.uq outputs (nothing recomputed).

Usage:
    python plot_posteriors_lv_patient_v2.py --root results/patient/uq/tissue
    python plot_posteriors_lv_patient_v2.py --root results/patient/uq/tissue --n-samples 3
Needs plot_lv_views.py and plot_uq_lv_patient.py in the same folder.
"""

import argparse
from pathlib import Path

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cardiac_uq.viz import add_colorbar, get_cmap, show_image as show
from paper_style import apply_paper_style, save_figure
from patient.plot_lv_views import read_case
from patient.plot_uq_lv_patient import renderer


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/patient/uq/tissue")
    ap.add_argument("--case", default="tissue", help="file names uq_<case>.*")
    ap.add_argument("--n-samples", type=int, default=None,
                    help="Posterior samples to show (default: all found in the .h5)")
    ap.add_argument("--clim", type=float, nargs=2, default=[1.5, 8.0])
    ap.add_argument("--azimuth", type=float, default=0.0)
    ap.add_argument("--elevation", type=float, default=35.0)
    ap.add_argument("--zoom", type=float, default=1.3)
    ap.add_argument("--cmap", default="fast")
    ap.add_argument("--width", type=float, default=7.2, help="Figure width [in]")
    ap.add_argument("--use-tex", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    root = Path(a.root)
    h5 = root / f"uq_{a.case}.h5"
    with h5py.File(h5, "r") as f:
        names = list(f["Function"].keys())
    n_found = sum(1 for k in names if k.startswith("C_post_sample_"))
    ns = min(a.n_samples or n_found, n_found)
    if ns == 0:
        raise SystemExit(f"no C_post_sample_* in {h5}")
    fields = ["C_true", "C_map"] + [f"C_post_sample_{s}" for s in range(1, ns + 1)]
    pts, tet, v = read_case(h5, fields)

    apply_paper_style(use_tex=a.use_tex)
    cmap = get_cmap(a.cmap)
    clim = tuple(a.clim)
    render = renderer(pts, tet, a.azimuth, a.elevation, a.zoom)
    imgs = [render(v[k], cmap, clim) for k in fields]
    titles = ["Ground truth", "MAP"] + [f"Sample {s}" for s in range(1, ns + 1)]

    nc = len(imgs)
    aspect = np.median([im.shape[0] / im.shape[1] for im in imgs])
    cb_ratio = 0.6                                   # colour-bar column incl. its label
    w_panel = a.width * 0.97 / (nc + cb_ratio)
    fig = plt.figure(figsize=(a.width, w_panel * aspect + 0.45))
    gs = fig.add_gridspec(1, nc + 1, width_ratios=[1] * nc + [cb_ratio], wspace=0.04,
                          left=0.01, right=0.98, top=0.86, bottom=0.02)
    for j, (img, t) in enumerate(zip(imgs, titles)):
        show(fig.add_subplot(gs[0, j]), img, t)
    add_colorbar(fig, gs[0, nc], clim, cmap, r"$C$ [kPa]")

    out = a.out or str(root / "posteriors_lv_patient_v2")
    save_figure(fig, out)
    plt.close(fig)


if __name__ == "__main__":
    main()
