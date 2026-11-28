"""Adapt archived camera-frame modules to the public MSMT17 V1 crop names."""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


DATASET = 'msmt17'
CAMERAS = 15
FRAME_UNIT = 100
SESSION_GAP = 2_000_000
SESSIONS = tuple(f'{day}{part}' for day in ('0113', '0114', '0302', '0303')
                 for part in ('morning', 'noon', 'afternoon'))


@lru_cache(maxsize=150_000)
def parse_metadata(path):
    # The filename prefix and the detection index never influence the time score.
    _person, _order, camera, session, frame, *_ = Path(path).stem.split('_')
    return int(camera) - 1, SESSIONS.index(session), int(frame)


def metadata(rows):
    values = np.asarray([parse_metadata(row.path) for row in rows], dtype=np.int32)
    if (values[:, 0] != [row.cam for row in rows]).any() or not (values[:, 0] < CAMERAS).all():
        raise ValueError('MSMT17 crop camera does not match the official file')
    return values[:, 0], values[:, 1], values[:, 2] * FRAME_UNIT


def camera_time(rows, dataset):
    if dataset != DATASET:
        raise ValueError(f'Incorrect MSMT17 geometry dataset: {dataset}')
    camera, session, frame = metadata(rows)
    return camera, session * SESSION_GAP + frame


def completion_metadata(rows, dataset):
    if dataset != DATASET:
        raise ValueError(dataset)
    return metadata(rows)


def fit_transition_counts(rows, dataset):
    from reid3d.camera_prior import SIGNED_ZERO, signed_bins

    if dataset != DATASET or any(Path(row.path).parent.name != 'bounding_box_train' for row in rows):
        raise ValueError('Camera priors fit exclusively on certified training identities')
    cameras, sessions, frames = metadata(rows)
    tracks = defaultdict(lambda: defaultdict(list))
    for row, camera, session, frame in zip(rows, cameras, sessions, frames, strict=True):
        tracks[row.pid, session][int(camera)].append(int(frame))
    counts = np.zeros((CAMERAS, CAMERAS, SIGNED_ZERO * 2 + 1), dtype=np.float64)
    support = np.zeros((CAMERAS, CAMERAS), dtype=np.int32)
    for track in tracks.values():
        for first, a in sorted(track.items()):
            a = np.asarray(a)
            for second, b in sorted(track.items()):
                if second < first:
                    continue
                d = (np.asarray(b)[None, :] - a[:, None]).ravel()
                if first == second:
                    d = d[~np.eye(len(a), dtype=bool).ravel()]
                if not len(d):
                    continue
                frequencies = np.bincount(signed_bins(d), minlength=counts.shape[-1]) / len(d)
                counts[first, second] += frequencies
                support[first, second] += 1
                if first != second:
                    counts[second, first] += frequencies[::-1]
                    support[second, first] += 1
    if not np.all(support.sum(1) > 0):
        raise ValueError('Insufficient original training data for one or more MSMT17 cameras')
    print('MSMT_TIME_FIT', len({r.pid for r in rows}), int(support.sum()), dict(Counter(sessions.tolist())), flush=True)
    return counts, support


@contextmanager
def adapt_archived_modules(*, ranking, graph, timed, appearance_distance):
    """Route dataset-specific metadata and distance entry points to MSMT17."""
    from reid3d import camera_prior

    sdk = [module for name, module in list(sys.modules.items()) if name.startswith('reid3d.') and module]
    with ExitStack() as stack:
        stack.enter_context(patch.dict(camera_prior.CAMERA_COUNTS, {DATASET: CAMERAS}))
        for module in sdk:
            if hasattr(module, 'camera_time'):
                stack.enter_context(patch.object(module, 'camera_time', camera_time))
            if hasattr(module, 'fit_transition_counts'):
                stack.enter_context(patch.object(module, 'fit_transition_counts', fit_transition_counts))
            if module.__name__.endswith('surface_completion_features'):
                stack.enter_context(patch.object(module, '_metadata', completion_metadata))
        stack.enter_context(patch.object(ranking, 'make_graph_inputs', graph))
        stack.enter_context(patch.object(ranking, 'add_time', timed))
        stack.enter_context(patch.object(ranking, 'appearance_distance', appearance_distance))
        yield
