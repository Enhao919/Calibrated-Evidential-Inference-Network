"""Official MSMT17 V1 split loading and independent GHUM extraction."""

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np


SEED = 1703
CAMERAS = 15
GIB = 1024 ** 3
RGB_KEYS = ("global", "foreground", "parts", "visibility")
SPLIT_COUNTS = {"train": 30248, "val": 2373, "query": 11659, "gallery": 82161}
NAMING = re.compile(r"\d+_\d+_(\d+)_(\d{4}(?:morning|noon|afternoon))_(\d+)_(\d+)(?:_ex)?\.jpg", re.I)


def bootstrap(model_root):
    sys.path.insert(0, str(model_root))
    from reid3d.bootstrap import baseline_source
    baseline_source()


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_torch(path, payload):
    import torch
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_rows(data, split):
    from occreid.data import Sample

    folder = "train" if split in ("train", "val") else "test"
    result = []
    seen = set()
    for line in (data / f"list_{split}.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        relative, label = line.split()
        path = Path(relative)
        match = NAMING.fullmatch(path.name)
        if path.is_absolute() or ".." in path.parts or match is None or relative in seen:
            raise ValueError(f"Invalid or duplicate {split} manifest record: {relative}")
        camera = int(match[1]) - 1
        absolute = data / folder / path
        if not absolute.is_file() or not 0 <= camera < CAMERAS:
            raise ValueError(f"Missing image or invalid camera in {split}: {relative}")
        result.append(Sample(str(absolute), int(label), camera, len(result)))
        seen.add(relative)
    if len(result) != SPLIT_COUNTS[split]:
        raise ValueError(f"Expected {SPLIT_COUNTS[split]} images in {split}, found {len(result)}")
    return result


def phase_data(root, phase):
    if phase == "train":
        rows = read_rows(root, "train") + read_rows(root, "val")
        if len({r.path for r in rows}) != len(rows) or len({r.pid for r in rows}) != 1041:
            raise ValueError("Original MSMT17 training manifests have unexpected paths or identities")
        return [replace(r, source=i) for i, r in enumerate(rows)], 0
    query, gallery = read_rows(root, "query"), read_rows(root, "gallery")
    if len({r.pid for r in (*query, *gallery)}) != 3060:
        raise ValueError("Unexpected MSMT17 official test identity count")
    return [*query, *gallery], len(query)


def split_training(rows):
    people = np.asarray(sorted({r.pid for r in rows}))
    validation = set(np.random.default_rng(SEED).permutation(people)[:len(people) // 5].tolist())
    return set(people.tolist()) - validation, validation


def fit_order(rows, identities):
    """Select train-only validation probes with positive cross-camera gallery matches."""
    people = defaultdict(list)
    for index, row in enumerate(rows):
        if row.pid in identities:
            people[row.pid].append(index)
    rng = np.random.default_rng(SEED)
    queries, gallery = [], []
    for person in sorted(people):
        indices = people[person]
        cameras = sorted({rows[i].cam for i in indices})
        if len(cameras) < 2:
            gallery.extend(indices)
            continue
        probe_camera = int(rng.choice(cameras))
        queries.extend(i for i in indices if rows[i].cam == probe_camera)
        gallery.extend(i for i in indices if rows[i].cam != probe_camera)
    if not queries or not gallery:
        raise ValueError("No valid cross-camera validation directions")
    return np.asarray([*queries, *gallery]), len(queries)


def identity_signature(rows):
    records = "\n".join(f"{Path(row.path).parent.name}/{Path(row.path).name}|{row.pid}|{row.cam}"
                        for row in rows)
    return hashlib.sha256(records.encode()).hexdigest()
