"""Command-line options with defaults from a JSON config file.

    args = parse_args(parser, kind="map")

The config is --config FILE, or by default configs/<kind>_ellipsoid.json for
--mesh ellipsoid and configs/<kind>_patient.json for a .vtu mesh. Its keys are
option names (dest, with underscores) and set the defaults; options given on the
command line win. Keys starting with "_" are comments. Every key must be an
option of the parser (typos are errors).
"""

import argparse
import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def default_config(kind, mesh):
    geo = "ellipsoid" if str(mesh) == "ellipsoid" else "patient"
    return CONFIG_DIR / f"{kind}_{geo}.json"


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def parse_args(parser, kind, argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--mesh", "--vtu", dest="mesh", default="ellipsoid")
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(argv)
    path = Path(known.config) if known.config else default_config(kind, known.mesh)
    cfg = load_config(path)
    dests = {a.dest for a in parser._actions}
    unknown = sorted(set(cfg) - dests)
    if unknown:
        raise SystemExit(f"{path}: unknown option(s) {unknown}")
    parser.set_defaults(**cfg)
    args = parser.parse_args(argv)
    args.config = str(path)
    return args
