"""
test_viz_tables.py
------------------
Unit tests of cardiac_uq.viz and cardiac_uq.tables (no dolfinx needed).

    python -m tests.test_viz_tables          # or: pytest tests/test_viz_tables.py
"""

import tempfile
from pathlib import Path

import numpy as np

from cardiac_uq.tables import booktabs, num_tex, pct_tex, sci_tex
from cardiac_uq.viz import FAST, boundary_faces, crop_white, get_cmap, read_case


def test_number_formats():
    assert sci_tex(3.21e-7, 1) == "$3.2\\times10^{-7}$"
    assert num_tex(0.0123) == "$0.01$" and num_tex(123.456) == "$123.5$"
    assert num_tex(3.2e-6) == "$3.20\\times10^{-6}$" and num_tex(0.0) == "$0$"
    assert num_tex(None) == "--" and pct_tex(None) == "--" and pct_tex(0.0512) == "$5.12$"


def test_booktabs_layout():
    t = booktabs("lc", [["a", "$1$"], r"\midrule", "b & $2$ \\\\"], header="x & y",
                 caption="Cap", label="tab:x", comment="note")
    assert t == ("% note\n\\begin{table}[htbp]\n\\centering\n\\caption{Cap}\n\\label{tab:x}\n"
                 "\\begin{tabular}{lc}\n\\toprule\nx & y \\\\\n\\midrule\na & $1$ \\\\\n"
                 "\\midrule\nb & $2$ \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    t = booktabs("l", [["a"]], table_env=False)
    assert t == "\\begin{tabular}{l}\n\\toprule\na \\\\\n\\bottomrule\n\\end{tabular}\n"


def test_cmap():
    cm = get_cmap("fast")
    assert np.allclose(cm(0.0)[:3], FAST[0][1], atol=1e-3)
    assert np.allclose(cm(1.0)[:3], FAST[-1][1], atol=1e-3)
    assert get_cmap("viridis").name == "viridis"


def test_crop_white():
    img = np.full((50, 60, 3), 255, dtype=np.uint8)
    img[10:20, 30:40] = 0
    out = crop_white(img, pad=2)
    assert out.shape == (14, 14, 3)
    img[:, :] = 0                                         # nothing to crop, pad clipped
    assert crop_white(img).shape == img.shape
    assert crop_white(np.full((5, 5, 3), 255, np.uint8)).shape == (5, 5, 3)


def test_boundary_faces_of_two_tets():
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])          # share the face (1, 2, 3)
    f = boundary_faces(tets)
    keys = {tuple(sorted(r)) for r in f}
    assert len(f) == 6 and (1, 2, 3) not in keys


def test_read_case():
    import h5py
    pts = np.random.default_rng(0).random((5, 3))
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    with tempfile.TemporaryDirectory() as d:
        h5 = Path(d) / "case.h5"
        with h5py.File(h5, "w") as f:
            f.create_dataset("Mesh/mesh/geometry", data=pts)
            f.create_dataset("Mesh/mesh/topology", data=tets)
            f.create_dataset("Function/C/0", data=np.arange(5.0).reshape(-1, 1))
            f.create_dataset("Function/tissue/0", data=np.array([[0.0], [1.0]]))
        p, t, v = read_case(h5, ["C"])
        assert np.array_equal(p, pts) and np.array_equal(t, tets)
        assert np.array_equal(v["C"], np.arange(5.0))
        try:
            read_case(h5, ["tissue"])
        except ValueError:
            pass
        else:
            raise AssertionError("a cell field was accepted with nodal_only=True")
        assert read_case(h5, ["tissue"], nodal_only=False)[2]["tissue"].size == 2
        try:
            read_case(h5, ["missing"])
        except KeyError:
            pass
        else:
            raise AssertionError("a missing field did not raise")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as err:
            failed += 1
            print(f"  FAIL  {t.__name__}: {err}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
