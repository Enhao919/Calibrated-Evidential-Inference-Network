"""Score local geometry and robust part-distance corrections around a frozen reference."""

from dataclasses import dataclass

import numpy as np
import torch

from . import offset_rank


VARIANTS = ("robust_part_distance", "shared_fitted_head", "fitted_depth_delta")
GRID = ((.00, .018, .0), (.025, .018, .0), (.045, .018, .0), (.065, .030, .0),
        (.00, .018, .85), (.025, .018, .85), (.045, .018, .85), (.065, .030, .85),
        (.035, .045, .85))
FIT_OFFSET = .30


@dataclass(frozen=True)
class Parts:
    plane: np.ndarray
    fitted_plane: np.ndarray
    real: np.ndarray
    donor: np.ndarray
    permuted: np.ndarray
    trust: np.ndarray


def fit(evidence, labels, weights, timed, iterations):
    plane = evidence["plane"]
    delta = (evidence["aligned"] - plane) * plane[:, -3, None]
    limit = np.quantile(np.abs(delta), .97, axis=0).astype(np.float32)
    fixed = offset_rank.fit(plane, labels, weights, FIT_OFFSET * timed, iterations, center=True)
    # Low-evidence groups retain the timed anchor through a fixed, tempered offset.
    zero = np.zeros_like(timed)
    depth = offset_rank.fit(np.clip(delta, -limit, limit), labels, weights, zero, iterations)
    return dict(plane=fixed, depth=depth, limit=torch.from_numpy(limit))


def _depth_score(name, current, flat, fitted, plane):
    if name == "robust_part_distance":
        return ((current[:, -2] - flat[:, -2]) / .042).clip(-1, 1)
    if name == "shared_fitted_head":
        difference = offset_rank.correction(current, fitted["plane"]) - plane
        return (difference / .25).clip(-1, 1)
    if name == "fitted_depth_delta":
        limit = fitted["limit"].numpy()
        delta = (current - flat) * flat[:, -3, None]
        return offset_rank.correction(np.clip(delta, -limit, limit), fitted["depth"])
    raise ValueError(f"Unknown local verifier {name!r}")


def predict(name, fitted, evidence):
    flat = evidence["plane"]
    fitted_plane = offset_rank.correction(flat, fitted["plane"])
    plane = (flat[:, -2] / .13).clip(-1, 1) if name == "robust_part_distance" else fitted_plane
    delta = {role: _depth_score(name, evidence[role], flat, fitted, fitted_plane)
             for role in ("plane", "aligned", "donor", "permuted")}
    trust = flat[:, -3]
    if name != "fitted_depth_delta":
        delta = {role: value * trust for role, value in delta.items()}
    if np.any(delta["plane"]) or not np.any(delta["aligned"]) or not np.any(delta["aligned"] != delta["donor"]):
        raise ValueError("Projected depth must be neutral and aligned and donor depth must differ")
    return Parts(plane, fitted_plane, delta["aligned"], delta["donor"], delta["permuted"], trust)


def corrections(reference, parts, weights):
    beta, gamma, fallback = weights
    rgb = beta * parts.plane
    lifted = gamma * parts.real
    donor = gamma * parts.donor
    permuted = gamma * parts.permuted
    trust = 1 - fallback * (1 - parts.trust)
    projected = reference["projected_pool"]
    projected_donor = reference["projected_donor_pool"]
    base = reference["aligned"] if fallback == 0 else projected + trust * (reference["aligned"] - projected)
    return {
        "aligned": base + rgb + lifted,
        "fit_plane": reference["fit_plane"] + beta * parts.fitted_plane,
        "projected_plane": reference["projected_plane"] + rgb,
        "projected_pool": reference["projected_pool"] + rgb,
        "shuffled": projected_donor + trust * (reference["shuffled"] - projected_donor) + rgb + donor,
        "depth_permuted": projected + trust * (reference["depth_permuted"] - projected) + rgb + permuted,
        "projected_local": base + rgb,
        "donor_local": base + rgb + donor,
        "permuted_local": base + rgb + permuted,
        "local_depth_only": base + lifted,
        "reference_trust_only": base,
    }
