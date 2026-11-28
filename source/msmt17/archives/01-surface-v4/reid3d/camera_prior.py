"""Fit a camera-pair time likelihood using only the labeled training partition."""

from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d


SOURCE = "https://github.com/Wanggcong/Spatial-Temporal-Re-identification/blob/master/prepare.py"
# Public camera sequence lengths from the published st-ReID preprocessing.
MARKET_SEQUENCE_LENGTHS = (
    (72681, 74546, 74881, 74661, 74891, 54346),
    (163691, 164677, 98102),
    (161708, 161769, 104469),
    (72107, 72373, 74810, 74541, 74910, 50616),
    (161095, 161724, 103487),
    (87551, 131268, 95817, 30952),
)
MARKET_CAMERA_FRAME = re.compile(r"c([1-6])s([1-9][0-9]*)_([0-9]+)_[0-9]+(?:\.jpg){1,2}", re.I)
DUKE_CAMERA_FRAME = re.compile(r"c([1-8])_f([0-9]+)\.(?:jpeg|jpg|png)", re.I)
CAMERA_COUNTS = {"market": 6, "occluded-duke": 8}

FRAME_BIN = 100
MAX_FRAME_DIFFERENCE = 500_000
SIGNED_ZERO = MAX_FRAME_DIFFERENCE // FRAME_BIN
PROBABILITY_FLOOR = .015


def camera_time(rows, dataset):
    cameras, frames = [], []
    for row in rows:
        # The person identifier prefix is never parsed by the metadata function.
        _, _, metadata = Path(row.path).name.partition("_")
        if dataset == "market":
            match = MARKET_CAMERA_FRAME.fullmatch(metadata)
            if match is None:
                raise ValueError("Unsupported Market sequence and frame metadata")
            camera, sequence, frame = map(int, match.groups())
            lengths = MARKET_SEQUENCE_LENGTHS[camera - 1]
            if not 1 <= sequence <= len(lengths):
                raise ValueError("Unknown Market camera segment")
            frame += sum(lengths[:sequence - 1])
        elif dataset == "occluded-duke":
            match = DUKE_CAMERA_FRAME.fullmatch(metadata)
            if match is None:
                raise ValueError("Unsupported Duke camera and frame metadata")
            camera, frame = map(int, match.groups())
        else:
            raise ValueError("Unsupported benchmark")
        if camera - 1 != row.cam:
            raise ValueError("Public camera index disagrees with the benchmark reader")
        cameras.append(camera - 1)
        frames.append(frame)
    return np.asarray(cameras, dtype=np.int32), np.asarray(frames, dtype=np.int32)


def signed_bins(delta):
    positions = np.rint(delta / FRAME_BIN).astype(np.int32)
    return np.clip(positions + SIGNED_ZERO, 0, 2 * SIGNED_ZERO)


def fit_transition_counts(training, dataset):
    if not training or any(Path(row.path).parent.name != "bounding_box_train" for row in training):
        raise ValueError("Fit transition counts exclusively on original training images")
    cameras, frames = camera_time(training, dataset)
    groups = defaultdict(lambda: defaultdict(list))
    for row, camera, frame in zip(training, cameras, frames, strict=True):
        groups[row.pid][int(camera)].append(frame)
    ncam = CAMERA_COUNTS[dataset]
    counts = np.zeros((ncam, ncam, 2 * SIGNED_ZERO + 1), dtype=np.float64)
    support = np.zeros((ncam, ncam), dtype=np.int32)
    for by_camera in groups.values():
        for left in sorted(by_camera):
            a = np.asarray(by_camera[left], dtype=np.int32)
            for right in sorted(by_camera):
                if right < left:
                    continue
                b = np.asarray(by_camera[right], dtype=np.int32)
                differences = (b[None, :] - a[:, None]).ravel()
                if left == right:
                    differences = differences[~np.eye(len(a), dtype=bool).ravel()]
                if not len(differences):
                    continue
                bins = signed_bins(differences)
                histogram = np.bincount(bins, minlength=counts.shape[-1]) / len(bins)
                counts[left, right] += histogram
                support[left, right] += 1
                if left != right:
                    counts[right, left] += histogram[::-1]
                    support[right, left] += 1
    if len(groups) < 2 or not support.sum():
        raise ValueError("Insufficient original training trajectories")
    return counts, support


def normalized_penalty(counts, support, smoothing_frames):
    if not np.isfinite(smoothing_frames) or smoothing_frames <= 0:
        raise ValueError("Require a positive smoothing bandwidth")
    # Pool signed directions symmetrically for a neutral fallback for uncommon camera pairs.
    pooled = counts.sum(axis=(0, 1), keepdims=True)
    pooled /= pooled.sum()
    mass = counts + 3.0 * pooled
    smoothed = gaussian_filter1d(mass, smoothing_frames / FRAME_BIN, axis=-1, mode="constant")
    relative = smoothed / smoothed.max(axis=-1, keepdims=True)
    cost = -np.log(np.clip(relative, PROBABILITY_FLOOR, 1)) / -np.log(PROBABILITY_FLOOR)
    # Some cameras have little observed training support, so rely less on those estimates.
    reliability = support[..., None] / (support[..., None] + 12.0)
    result = reliability * cost + (1.0 - reliability) * .5
    return result.astype(np.float32)


def transition_matrix(cameras, frames, penalty, chunk=192):
    result = np.empty((len(frames), len(frames)), dtype=np.float32)
    for left in range(0, len(frames), chunk):
        rows = slice(left, left + chunk)
        bins = signed_bins(frames[None, :] - frames[rows, None])
        result[rows] = penalty[cameras[rows, None], cameras[None, :], bins]
    np.fill_diagonal(result, 0)
    return result


