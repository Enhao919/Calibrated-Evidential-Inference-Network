"""Fit and apply the geometry correction with original-training identities."""

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F
from . import surface_match


RGB_KEYS = ("global", "foreground", "parts", "visibility")
RGB_FEATURES = ("native_distance", "global_cosine", "foreground_cosine", "mean_shared_visibility")
CONTROLS = ("aligned", "planar", "texture", "points_only", "balanced")


def geometry_bank(rgb, geometry, device, mode, donors=None):
    xyz, normals, valid = (geometry[k].to(device) for k in ("xyz", "normals", "valid"))
    if donors is not None:
        donors = torch.as_tensor(donors, device=device)
        # Keep the receiver's appearance and support mask.
        alternate = valid[donors][..., None]
        xyz = torch.where(alternate, xyz[donors], xyz)
        normals = torch.where(alternate, normals[donors], normals)
    if mode == "points_only":
        normals = torch.zeros_like(normals)
    bank_mode = "aligned" if mode in ("balanced", "points_only") else mode
    return surface_match.build_bank(rgb["tokens"].to(device), rgb["masks"].to(device),
                                    xyz, normals, valid, mode=bank_mode)


def geometry_features(bank, pairs, mode):
    output = surface_match.pair_features(bank, torch.from_numpy(pairs), balanced=mode == "balanced")
    result = output.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite surface pairwise features ({mode})")
    return result


def camera_derangement(cameras):
    """Permute whole 3D estimates within observed cameras, without identities."""
    rng = np.random.default_rng(20261121)
    donors = np.arange(len(cameras))
    for camera in np.unique(cameras):
        indices = rng.permutation(np.flatnonzero(cameras == camera))
        donors[indices] = np.roll(indices, 1)
    return donors


def training_pairs(rows, appearance, negatives=3):
    """Find hard genuine/impostor groups matched to the same target camera."""
    if not rows or any("bounding_box_train" != str(row.path).replace("\\","/").split("/")[-2] for row in rows):
        raise ValueError("Geometry supervision must originate in bounding_box_train")
    ids = np.array([row.pid for row in rows])
    cameras = np.array([row.cam for row in rows])
    targets = {c: np.flatnonzero(cameras == c) for c in np.unique(cameras)}
    rng = np.random.default_rng(1703)
    pairs, labels, owner = [], [], []
    for query, camera in enumerate(cameras):
        others = ids == ids[query]
        possible = np.unique(cameras[others & (cameras != camera)])
        for dest in rng.permutation(possible)[:2]:
            population = targets[dest]
            is_genuine = others[population]
            positive, negative = population[is_genuine], population[~is_genuine]
            if len(negative) < negatives:
                continue
            p = positive[np.argmin(appearance[query, positive])]
            nearest = np.argpartition(appearance[query, negative], negatives - 1)[:negatives]
            choices = [p, *negative[nearest]]
            pairs.extend((query, g) for g in choices)
            labels.extend([1, *([0] * negatives)])
            owner.extend([ids[query]] * len(choices))
    pairs = np.asarray(pairs, dtype=np.int64)
    if not len(pairs):
        raise ValueError("The fitting partition has no cross-camera identity contrasts")
    labels = np.asarray(labels, dtype=np.float64)
    total = np.bincount(owner)
    weights = np.where(labels == 1, negatives, 1) / total[np.asarray(owner)]
    weights /= weights.sum()
    return pairs, labels, weights


def rgb_features(rgb, pairs, native, device):
    """Matched image-only covariates for all geometry heads."""
    features = {k: rgb[k].to(device) for k in ("global", "foreground", "visibility")}
    for k in ("global", "foreground"):
        features[k] = F.normalize(features[k], dim=-1)
    result = np.empty((len(pairs), len(RGB_FEATURES)), dtype=np.float32)
    result[:, 0] = native[pairs[:, 0], pairs[:, 1]]
    for start in range(0, len(pairs), 8192):
        sl = slice(start, start + 8192)
        a, b = torch.from_numpy(pairs[sl]).to(device).unbind(1)
        result[sl, 1] = (features["global"][a] * features["global"][b]).sum(-1).cpu().numpy()
        result[sl, 2] = (features["foreground"][a] * features["foreground"][b]).sum(-1).cpu().numpy()
        visibility = features["visibility"]
        result[sl, 3] = torch.minimum(visibility[a], visibility[b]).float().mean(-1).cpu().numpy()
    return result


def _loss(matrix, target, sample_weight, theta, ridge):
    logits = matrix @ theta
    return float(sample_weight @ (np.logaddexp(0, logits) - target * logits) +
                 0.5 * np.dot(theta * ridge, theta))


def fit_logistic(features, target, sample_weight, iterations, initial=None, *, objective="pair"):
    """Deterministic damped Newton training with a resumable objective."""
    mean = np.average(features, weights=sample_weight, axis=0)
    variance = np.average((features - mean) ** 2, weights=sample_weight, axis=0)
    scale = np.sqrt(np.maximum(variance, 1e-6))
    matrix = np.column_stack((np.ones(len(features)), (features - mean) / scale))
    if objective == "contrast":
        labels = target.reshape(-1, 4)
        if not (labels[:, 0] == 1).all() or not (labels[:, 1:] == 0).all():
            raise ValueError("Ranking contrasts expect one positive and three matched negatives per group")
        groups = matrix.reshape(len(labels), 4, -1)
        preference = (groups[:, :1] - groups[:, 1:]).reshape(-1, matrix.shape[1])
        pair_weight = np.repeat(sample_weight[::4] / 3, 3)
        target = np.r_[np.ones(len(preference)), np.zeros(len(preference))]
        matrix = np.concatenate((preference, -preference))
        sample_weight = np.tile(pair_weight, 2)
        sample_weight /= sample_weight.sum()
    theta = np.zeros(matrix.shape[1], dtype=np.float64)
    trace = []
    if initial is not None:
        theta = initial["theta"].numpy().copy()
        if not np.array_equal(initial["mean"].numpy(), mean) or not np.array_equal(initial["scale"].numpy(), scale):
            raise ValueError("The saved fit normalization differs from the current fitting pairs")
        trace = list(initial["loss"])
    ridge = np.r_[1e-6, np.full(len(mean), .015)]
    for _ in range(iterations):
        p = expit(matrix @ theta)
        curvature = sample_weight * p * (1 - p)
        gradient = matrix.T @ (sample_weight * (p - target)) + ridge * theta
        hessian = (matrix.T * curvature) @ matrix + np.diag(ridge)
        step = np.linalg.solve(hessian, gradient)
        previous = _loss(matrix, target, sample_weight, theta, ridge)
        speed = 1.0
        while speed > 1 / 1024 and _loss(matrix, target, sample_weight, theta - speed * step, ridge) > previous:
            speed *= 0.5
        theta -= speed * step
        trace.append(_loss(matrix, target, sample_weight, theta, ridge))
        if np.max(np.abs(speed * step)) <= 1e-8:
            break
    return dict(mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                theta=torch.from_numpy(theta), loss=trace)


def logits(features, trained):
    mean, scale, theta = (trained[k].numpy() for k in ("mean", "scale", "theta"))
    return ((features - mean) / scale) @ theta[1:] + theta[0]


def correction(prediction, reference):
    """Bound the incremental log odds relative to the matched reference."""
    evidence = prediction - reference
    return -np.tanh(evidence * .5).astype(np.float32)
