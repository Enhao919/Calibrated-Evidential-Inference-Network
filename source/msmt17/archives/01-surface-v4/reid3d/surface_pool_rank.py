"""Calibrate small corrections from the pooled visual distance and legacy shape."""

from dataclasses import dataclass

import numpy as np
import torch

from . import offset_rank


GRIDS = {
    "shared_plane_head": ((.00, .12, .03), (.015, .12, .03), (.03, .12, .03),
                          (.015, .22, .03), (.03, .22, .00), (.015, .16, .055)),
    "learned_depth_delta": ((.00, .010, .03), (.015, .010, .03), (.03, .010, .03),
                           (.015, .022, .03), (.03, .022, .00), (.015, .013, .055)),
    "pooled_euclidean": ((.00, .30, .03), (.015, .30, .03), (.03, .30, .03),
                         (.015, .55, .03), (.03, .55, .00), (.015, .42, .055)),
}
PLANE_OFFSET_FRACTION = .25


@dataclass(frozen=True)
class Corrections:
    plane: np.ndarray
    pool: np.ndarray
    donor_pool: np.ndarray
    permuted_pool: np.ndarray
    shape: np.ndarray
    donor_shape: np.ndarray


def fit(evidence, geometry, labels, group_weights, timed, iterations):
    plane = offset_rank.fit(evidence["plane"], labels, group_weights, PLANE_OFFSET_FRACTION * timed,
                            iterations, center=True)
    delta = evidence["real"] - evidence["plane"]
    limit = np.quantile(np.abs(delta), .97, axis=0).astype(np.float32)
    residual = offset_rank.fit(np.clip(delta, -limit, limit), labels, group_weights, np.zeros_like(timed), iterations)
    shape = offset_rank.fit(geometry, labels, group_weights, np.zeros_like(timed), iterations)
    return dict(plane=plane, residual=residual, residual_limit=torch.from_numpy(limit), shape=shape)


def _pool_correction(name, current, plane, fitted, plane_correction):
    if name == "shared_plane_head":
        return (offset_rank.correction(current, fitted["plane"]) - plane_correction).clip(-.22, .22)
    if name == "pooled_euclidean":
        return (current[:, -1] - plane[:, -1]).clip(-.075, .075)
    if name == "learned_depth_delta":
        limit = fitted["residual_limit"].numpy()
        return offset_rank.correction(np.clip(current - plane, -limit, limit), fitted["residual"])
    raise ValueError(f"Unregistered prototype correction {name!r}")


def predict(name, fitted, evidence, geometry, donor_shape):
    plane = evidence["plane"]
    baseline = offset_rank.correction(plane, fitted["plane"])
    residuals = {arm: _pool_correction(name, evidence[arm], plane, fitted, baseline)
                 for arm in ("real", "plane", "donor", "permuted")}
    if np.any(residuals["plane"]) or not np.any(residuals["real"] != residuals["donor"]):
        raise ValueError("Real, planar, and wrong-depth prototype branches are inconsistent")
    return Corrections(baseline, residuals["real"], residuals["donor"], residuals["permuted"],
                       offset_rank.correction(geometry, fitted["shape"]),
                       offset_rank.correction(donor_shape, fitted["shape"]))


def blend(parts, weights):
    beta, alpha, gamma = weights
    plane = beta * parts.plane
    geometry = gamma * parts.shape
    return dict(aligned=plane + alpha * parts.pool + geometry,
                fit_plane=plane, projected_plane=plane,
                projected_pool=plane + geometry,
                shuffled=plane + alpha * parts.donor_pool + gamma * parts.donor_shape,
                depth_permuted=plane + alpha * parts.permuted_pool + geometry,
                geometry_only=geometry)
