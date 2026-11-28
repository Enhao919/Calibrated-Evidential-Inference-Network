"""Portable instance of the recorded MSMT17 model registration."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

NODES = (1, *range(15, 200, 15), 200)
GPU_UUIDS = {0: os.environ.get('REID_MSMT_GPU_UUID', '')}


@dataclass(frozen=True)
class Variant:
    key: str
    name: str
    appearance: str
    geometry: str
    anchor_weight: float


REGISTRATION = json.loads(Path(__file__).with_name('archives.json').read_bytes())
MODELS = {key: Variant(**{name: value[name] for name in Variant.__dataclass_fields__})
          for key, value in REGISTRATION.items()}
