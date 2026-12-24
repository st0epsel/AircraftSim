"""Import a JSBSim aircraft into src/aircraftsim/aircraft/data/<model>.json.

uv run python tools/jsbsim_import.py c172p [--root <jsbsim root dir>]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from aircraftsim.importers.jsbsim import write_spec

DATA = Path(__file__).resolve().parents[1] / "src" / "aircraftsim" / "aircraft" / "data"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("model")
    ap.add_argument("--root", default=None, help="JSBSim root dir (default: the pip package's)")
    a = ap.parse_args()
    print("wrote", write_spec(a.model, DATA / f"{a.model}.json", a.root))
