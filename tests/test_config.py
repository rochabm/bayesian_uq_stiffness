"""
test_config.py
--------------
Unit tests of cardiac_uq.config (no dolfinx needed).

    python -m tests.test_config          # or: pytest tests/test_config.py
"""

import argparse
import json
import tempfile
from pathlib import Path

from cardiac_uq.config import CONFIG_DIR, parse_args


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", "--vtu", dest="mesh", default="ellipsoid")
    p.add_argument("--config")
    p.add_argument("--gamma", type=float)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--step-cutting", action=argparse.BooleanOptionalAction)
    return p


def write(d):
    f = Path(tempfile.mkdtemp()) / "c.json"
    f.write_text(json.dumps(d))
    return str(f)


def test_defaults_and_override():
    c = write({"_comment": "x", "gamma": 1.5, "cases": ["a"], "step_cutting": True})
    a = parse_args(parser(), "map", ["--config", c])
    assert a.gamma == 1.5 and a.cases == ["a"] and a.step_cutting is True and a.config == c
    a = parse_args(parser(), "map", ["--config", c, "--gamma", "2", "--no-step-cutting"])
    assert a.gamma == 2.0 and a.step_cutting is False


def test_unknown_key_is_an_error():
    c = write({"gama": 1.0})
    try:
        parse_args(parser(), "map", ["--config", c])
    except SystemExit as e:
        assert "gama" in str(e)
        return
    raise AssertionError("a misspelled config key was accepted")


def test_config_chosen_by_mesh():
    for argv, name in ((["--mesh", "ellipsoid"], "map_ellipsoid.json"),
                       (["--vtu", "data/P.vtu"], "map_patient.json"),
                       (["--mesh", "data/P.vtu"], "map_patient.json")):
        p = argparse.ArgumentParser()
        p.add_argument("--mesh", "--vtu", dest="mesh", default="ellipsoid")
        p.add_argument("--config")
        for k in json.loads((CONFIG_DIR / name).read_text()):
            if not k.startswith("_"):
                p.add_argument(f"--{k}", dest=k, nargs="*")
        a = parse_args(p, "map", argv)
        assert Path(a.config).name == name, (argv, a.config)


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
