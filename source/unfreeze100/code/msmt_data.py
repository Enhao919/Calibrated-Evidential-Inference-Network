"""Record dataset signatures and training progress."""

import hashlib
import json
import os
from pathlib import Path


SEED = 1703


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def identity_signature(rows):
    records = "\n".join(f"{Path(row.path).parent.name}/{Path(row.path).name}|{row.pid}|{row.cam}"
                        for row in rows)
    return hashlib.sha256(records.encode()).hexdigest()
