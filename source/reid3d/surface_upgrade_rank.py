"""Identity-balanced paired score calibration with a planar counterfactual."""

from dataclasses import dataclass

import numpy as np
import torch

from . import offset_rank


LEGACY = "legacy_no_offset"
JOINT = {
    "joint_ungated": {"reliability": False, "training_offset_fraction": 0.},
    "joint_reliable": {"reliability": True, "training_offset_fraction": 0.},
    "joint_partial_offset": {"reliability": True, "training_offset_fraction": .25},
}
VARIANTS = (LEGACY, *JOINT)
LEGACY_WEIGHTS = (.012, .03, .06, .10)
JOINT_WEIGHTS = ((.04, .015), (.08, .02), (.12, .025), (.08, .04))


@dataclass(frozen=True)
class Corrections:
    appearance: np.ndarray
    geometry: np.ndarray
    fit_plane: np.ndarray


def grid(name, old_recipe):
    if name == LEGACY:
        return [(old_recipe["plane_weight"], weight) for weight in LEGACY_WEIGHTS]
    return JOINT_WEIGHTS


def _appearance_parameters(features):
    low, median, high = np.quantile(features, (.02, .5, .98), axis=0).astype(np.float32)
    return {key: torch.from_numpy(x) for key, x in zip(("low", "center", "high"), (low, median, high), strict=True)}


def _appearance_transform(features, parameters):
    low, center, high = (parameters[key].numpy() for key in ("low", "center", "high"))
    return np.clip(features, low, high) - center


def _input(evidence, model, *, projected=False):
    appearance = _appearance_transform(evidence.appearance, model["appearance_parameters"])
    geometry = evidence.joint_geometry(model["reliability"])
    limit = model["geometry_limit"].numpy()
    geometry = np.zeros_like(geometry) if projected else np.clip(geometry, -limit, limit)
    return appearance, geometry


def fit(name, evidence, labels, weights, distances, iterations, *, original_variant):
    if name == LEGACY:
        return offset_rank.fit(evidence.gated[original_variant], labels, weights,
                               np.zeros_like(distances), iterations)
    settings = JOINT[name]
    appearance = _appearance_parameters(evidence.appearance)
    geometry = evidence.joint_geometry(settings["reliability"])
    limit = np.quantile(np.abs(geometry), .98, axis=0).astype(np.float32)
    model = {**settings, "appearance_parameters": appearance, "geometry_limit": torch.from_numpy(limit)}
    a, g = _input(evidence, model)
    offset = settings["training_offset_fraction"] * distances
    model["joint_head"] = offset_rank.fit(np.column_stack((a, g)), labels, weights, offset, iterations)
    model["plane_head"] = offset_rank.fit(a, labels, weights, offset, iterations)
    return model


def _joint_predict(name, evidence, model, *, projected):
    if name not in JOINT:
        raise ValueError(f"Unregistered paired scorer {name}")
    appearance, geometry = _input(evidence, model, projected=projected)
    head = model["joint_head"]
    weights = (head["theta"] / head["scale"]).numpy()
    split = appearance.shape[1]
    appearance_correction = -np.tanh(appearance @ weights[:split]).astype(np.float32)
    geometry_correction = -np.tanh(geometry @ weights[split:]).astype(np.float32)
    return Corrections(appearance_correction, geometry_correction,
                       offset_rank.correction(appearance, model["plane_head"]))


def predict(name, evidence, model, original, *, projected=False):
    if name != LEGACY:
        return _joint_predict(name, evidence, model, projected=projected)
    features = evidence.gated[original["recipe"]["variant"]]
    if projected:
        features = np.zeros_like(features)
    planar = offset_rank.correction(evidence.plane, original["plane_head"])
    return Corrections(planar, offset_rank.correction(features, model), planar)


def wrong_geometry(name, evidence, model, original):
    if name == LEGACY:
        return offset_rank.correction(evidence.gated[original["recipe"]["variant"]], model)
    geometry = evidence.joint_geometry(model["reliability"])
    limit = model["geometry_limit"].numpy()
    head = model["joint_head"]
    weights = (head["theta"] / head["scale"]).numpy()[-geometry.shape[1]:]
    return -np.tanh(np.clip(geometry, -limit, limit) @ weights).astype(np.float32)
