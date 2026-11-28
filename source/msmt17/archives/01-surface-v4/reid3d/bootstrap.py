"""Locate the shared archived appearance code in an extracted kit."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]


def baseline_source():
    path = Path(os.environ.get("REID3D_BASELINE_CODE", ROOT / "baseline_source" / "code")).resolve()
    if not (path / "occreid" / "__init__.py").is_file():
        raise FileNotFoundError(f"Shared SOLIDER/BPBreID source missing at {path}")
    if str(path) not in sys.path:
        sys.path.insert(0,str(path))
    return path

