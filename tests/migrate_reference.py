"""
migrate_reference.py
--------------------
One-off: move the Case 3 reference files to the output layout of drivers.map and
drivers.uq (C12). Only renames; the numbers are untouched.

    reference/patient/map/<x>_lv_patient.<ext>  ->  reference/patient/map/tissue/<x>_tissue.<ext>
        (m_map_lv_patient.npy -> m_map_newtoncg_tissue.npy)
    reference/patient/uq/<x>_lv_patient.<ext>   ->  reference/patient/uq/tissue/<x>_tissue.<ext>

and sets "case": "tissue" in the metrics files (it was "lv_patient").
Safe to run twice (does nothing the second time).

    python -m tests.migrate_reference [--reference reference]
"""

import argparse
import json
from pathlib import Path

RENAME = {"map": [("m_map_lv_patient", "m_map_newtoncg_tissue"), ("lv_patient", "tissue")],
          "uq": [("lv_patient", "tissue")]}


def migrate(src, rules):
    dst = src / "tissue"
    files = [f for f in src.glob("*lv_patient*") if f.is_file()]
    if not files:
        print(f"nothing to migrate in {src}")
        return
    dst.mkdir(exist_ok=True)
    for f in files:
        name = f.name
        for old, new in rules:
            name = name.replace(old, new)
        target = dst / name
        if f.name.startswith("metrics_") and f.suffix == ".json":
            d = json.loads(f.read_text())
            if d.get("case") == "lv_patient":
                d["case"] = "tissue"
            target.write_text(json.dumps(d, indent=2))
            f.unlink()
        else:
            f.rename(target)
        print(f"  {f}  ->  {target}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="reference")
    a = ap.parse_args()
    for part, rules in RENAME.items():
        migrate(Path(a.reference) / "patient" / part, rules)


if __name__ == "__main__":
    main()
