"""Dataset and identity partitions. Development reads the original training folder."""
from collections import defaultdict
from pathlib import Path
import hashlib
import random
import re
import numpy as np

from .bootstrap import baseline_source

baseline_source()
from occreid.data import Sample, read_dataset as read_duke_archive
from occreid.vei_validation import internal_identity_split

DATASETS = ("market", "occluded-duke")
OFFICIAL_COUNTS = {"market": (3368, 15913), "occluded-duke": (2210, 17661)}
TRAINING_COUNTS = {"market": (12936, 751), "occluded-duke": (15618, 702)}
TARGETS = {"market": .976, "occluded-duke": .856}
DATASET_REGEX = {
    "market": re.compile(r"(-?\d+)_c([1-6])s\d+_\d+_\d+(?:\.jpg){1,2}", re.IGNORECASE),
    "occluded-duke": re.compile(r"(-?\d+)_c([1-8])_f\d+\.(jpg|jpeg|png)", re.IGNORECASE),
}


def _read_split(directory, dataset):
    rows = []
    paths = sorted(directory.glob("*.jpg")) if dataset == "market" else sorted(directory.iterdir())
    for path in paths:
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        match = DATASET_REGEX[dataset].fullmatch(path.name)
        if match is None:
            raise ValueError(f"Malformed benchmark filename {path}")
        pid, camera = map(int, match.groups()[:2])
        if dataset == "market" and not -1 <= pid <= 1501:
            raise ValueError(f"Invalid Market-1501 identity at {path}")
        if pid >= 0:
            rows.append(Sample(str(path), pid, camera - 1, len(rows)))
    if not rows:
        raise ValueError(f"No benchmark crops in {directory}")
    return rows


def read_dataset(dataset, root, *, include_official=False):
    root = Path(root).expanduser().resolve()
    if dataset == "occluded-duke" and include_official:
        return read_duke_archive(root)
    train = _read_split(root / "bounding_box_train", dataset)
    identities = sorted({row.pid for row in train})
    if dataset == "market" and identities[0] <= 0:
        raise ValueError("Market-1501 training identities must be positive")
    mapping = {pid: label for label, pid in enumerate(identities)}
    fit = [Sample(row.path, mapping[row.pid], row.cam, row.source) for row in train]
    query, gallery = [], []
    if include_official:
        query = _read_split(root / "query", dataset)
        gallery = _read_split(root / "bounding_box_test", dataset)
        if set(mapping) & {r.pid for r in query + gallery}:
            raise ValueError("The official identities overlap the training identities")
    return dict(train=fit, query=query, gallery=gallery, num_classes=len(mapping), id_mapping=mapping, root=root)


def _stable_key(path):
    return hashlib.sha256(f"spacetime-v1:{Path(path).name}".encode()).digest()


def training_split(dataset, root, seed=42):
    data, split = internal_identity_split(read_dataset(dataset, root), .20, seed)
    groups = defaultdict(lambda: defaultdict(list))
    for row in data["query"] + data["gallery"]:
        groups[row.pid][row.cam].append(row)
    query, gallery = [], []
    for camera_group in groups.values():
        views = [sorted(camera_group[c], key=lambda row: _stable_key(row.path)) for c in sorted(camera_group)]
        selected = {rows[0].path for rows in views if len(rows) >= 2}
        if not selected:
            selected.add(views[0][0].path)
        for rows in views:
            for row in rows:
                (query if row.path in selected else gallery).append(row)
    identities = sorted(groups)
    random.Random(20261119).shuffle(identities)
    calibration = set(identities[::2])
    masks = dict(calibration=[row.pid in calibration for row in query],
                 confirmation=[row.pid not in calibration for row in query])
    views = defaultdict(set)
    for row in gallery:
        views[row.pid].add(row.cam)
    if any(not (views[row.pid] - {row.cam}) for row in query):
        raise ValueError("Each validation query needs a held cross-camera gallery positive")
    return data["train"], dict(query=query, gallery=gallery), masks, split["signature"]


def fingerprint(rows):
    """Relative sample signature, independent of the computer's dataset root."""
    return hashlib.sha256("\n".join(
        f"{Path(r.path).parent.name}/{Path(r.path).name}:{r.pid}:{r.cam}" for r in rows
    ).encode()).hexdigest()


def phase_rows(dataset, root, phase):
    if phase == "development":
        fit, held, masks, sig = training_split(dataset, root)
    elif phase == "official":
        data = read_dataset(dataset, root, include_official=True)
        fit, held, sig = data["train"], {k:data[k] for k in ("query", "gallery")}, None
        masks = {"official":[True] * len(held["query"])}
        if (len(fit),len({r.pid for r in fit})) != TRAINING_COUNTS[dataset]:
            raise ValueError("Unexpected original official training population")
        if tuple(len(held[k]) for k in ("query","gallery")) != OFFICIAL_COUNTS[dataset]:
            raise ValueError("Unexpected official single-query population or junk filtering")
    else:
        raise ValueError(phase)
    nfit, nq, ng = len(fit),len(held["query"]),len(held["gallery"])
    rows = fit + held["query"] + held["gallery"]
    if not all((nfit,nq,ng)) or len({r.path for r in rows}) != len(rows):
        raise ValueError("A benchmark partition is empty or repeats crop paths")
    return rows, dict(dataset=dataset, phase=phase, fit=nfit, query=nq, gallery=ng,
                      split_signature=sig, data_sha256=fingerprint(rows), masks=masks)


def evaluation_indices(index):
    """The development graph adds disjoint fitting negatives as gallery distractors."""
    nf, nq, ng = (index[k] for k in ("fit","query","gallery"))
    gallery = np.arange(nf+nq, nf+nq+ng)
    if index["phase"] == "development":
        gallery = np.r_[gallery,np.arange(nf)]
    return np.r_[np.arange(nf,nf+nq),gallery]
