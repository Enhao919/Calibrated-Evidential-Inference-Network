"""Calibrate bounded candidate-only corrections from completed part features."""

import numpy as np

from . import offset_rank


GRIDS = {
    "native_completion": (.18, .34, .50, .68, .85),
    "mixed_completion": (.18, .34, .50, .68, .85),
    "fitted_completion": (.018, .035, .05, .065, .085),
}


def fit(measured, labels, weights, offsets, iterations):
    offset = .25 * offsets
    return {name: offset_rank.fit(measured[name], labels, weights, offset, iterations)
            for name in ("real", "plane")}


def predict(name, measured, fitted):
    if name == "native_completion":
        scores = {key: features[:, 0].clip(-.18, .18) for key, features in measured.items()}
    elif name == "mixed_completion":
        scores = {key: (.7 * features[:, 0] + .3 * features[:, 2]).clip(-.18, .18)
                  for key, features in measured.items()}
    elif name == "fitted_completion":
        scores = {key: offset_rank.correction(features, fitted["real"]) for key, features in measured.items()}
    else:
        raise ValueError(f"Unknown completion variant {name!r}")
    plane = offset_rank.correction(measured["plane"], fitted["plane"]) if name == "fitted_completion" else scores["plane"]
    if not np.any(scores["real"]) or not np.any(scores["real"] != scores["donor"]):
        raise ValueError("Completion must affect the fixed pairs and respond to matching depth")
    return scores, plane


def blend(reference, scored, weight):
    parts, fitted_plane = scored
    base = reference["aligned"]
    return dict(aligned=base + weight * parts["real"],
                no_completion=base,
                fit_plane=reference["fit_plane"] + weight * fitted_plane,
                projected_plane=reference["projected_plane"] + weight * parts["plane"],
                projected_pool=reference["projected_pool"] + weight * parts["plane"],
                shuffled=reference["shuffled"] + weight * parts["donor"],
                depth_permuted=reference["depth_permuted"] + weight * parts["permuted"],
                plane_completion=base + weight * parts["plane"],
                donor_completion=base + weight * parts["donor"],
                permuted_completion=base + weight * parts["permuted"])
