"""Gather bounded appearance and 3D evidence on the registered candidate edges."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from . import geometry_verify as geometry


APPEARANCE_NAMES = geometry.PLANE_NAMES + (
    "global_cosine", "foreground_cosine", "visible_part_cosine", "best_two_part_cosine",
    "weakest_part_cosine", "upper_body_cosine", "lower_body_cosine", "shared_visibility",
)
GEOMETRY_NAMES = geometry.RELATION_NAMES + geometry.LAYER_NAMES


@dataclass(frozen=True)
class Evidence:
    plane: np.ndarray
    gated: dict[str, np.ndarray]
    appearance: np.ndarray | None = None
    ungated: np.ndarray | None = None
    quality: np.ndarray | None = None

    def joint_geometry(self, reliability):
        if self.ungated is None or self.quality is None:
            raise ValueError("This feature extraction did not request joint evidence")
        if not reliability:
            return self.ungated
        return np.column_stack((self.ungated, self.gated["combined"],
                                (self.quality[:, None] - .5) * self.ungated))


def _visible_mean(value, weight, fallback):
    total = weight.sum(1)
    return torch.where(total > 0, (value * weight).sum(1) / total.clamp_min(1e-6), fallback)


@torch.inference_mode()
def _robust_appearance(rgb, pairs, device):
    """Score the best supported parts alongside means over all shared parts."""
    bank = {key: F.normalize(rgb[key].to(device=device, dtype=torch.float32), dim=-1)
            for key in ("global", "foreground", "parts")}
    visibility = rgb["visibility"].to(device=device, dtype=torch.float32).clamp(0, 1)
    out = np.empty((len(pairs), len(APPEARANCE_NAMES) - len(geometry.PLANE_NAMES)), dtype=np.float32)
    for start in range(0, len(pairs), 768):
        block = slice(start, start + 768)
        left, right = torch.as_tensor(pairs[block], device=device).unbind(1)
        whole = (bank["global"][left] * bank["global"][right]).sum(-1)
        foreground = (bank["foreground"][left] * bank["foreground"][right]).sum(-1)
        part = (bank["parts"][left] * bank["parts"][right]).sum(-1).clamp(-1, 1)
        shared = visibility[left] * visibility[right]
        supported = shared > .25
        best = part.masked_fill(~supported, -2.).topk(2, dim=1).values
        best_two = _visible_mean(best, (best > -2).float(), foreground)
        weakest = part.masked_fill(~supported, 2.).amin(1)
        weakest = torch.where(supported.any(1), weakest, foreground)
        out[block] = torch.stack((whole, foreground, _visible_mean(part, shared, foreground),
                                 best_two, weakest, _visible_mean(part[:, :4], shared[:, :4], foreground),
                                 _visible_mean(part[:, 4:], shared[:, 4:], foreground), shared.mean(1)), 1).cpu().numpy()
    return out


def measure(rgb, depth, pairs, device, *, joint, appearance=True, donors=None):
    """Keep the legacy scorer's geometric features byte-compatible with its replay."""
    bank = geometry.make_bank(rgb, depth, device, donors=donors)
    plane, gated = geometry.pair_features(bank, pairs)
    if not joint:
        return Evidence(plane, gated)
    _, free = geometry.pair_features(bank, pairs, gate=False)
    capacity, quality = (bank[name].float() for name in ("capacity", "quality"))
    reliability = (capacity * quality).sum(1) / capacity.sum(1).clamp_min(1e-6)
    quality = reliability.cpu().numpy()
    quality = np.sqrt(quality[pairs[:, 0]] * quality[pairs[:, 1]])
    del bank
    rgb_pair = np.column_stack((plane, _robust_appearance(rgb, pairs, device))) if appearance else None
    return Evidence(plane, gated, rgb_pair, free["combined"], quality)


def audit_projection(rgb, depth, pairs, expected_plane, device, *, joint):
    """Project sampled dense point maps onto unit depth and rerun the surface measurement."""
    selected = np.linspace(0, len(pairs) - 1, min(len(pairs), 2048), dtype=np.int64)
    images, indices = np.unique(pairs[selected], return_inverse=True)
    sample = {key: depth[key][images] for key in ("fused_xyz", "normals", "valid", "reliability")}
    xyz = sample["fused_xyz"]
    sample["fused_xyz"] = xyz / xyz[..., 2:3]
    planar_rgb = {key: rgb[key][images] for key in ("tokens", "masks")}
    physical = measure(planar_rgb, sample, indices.reshape(-1, 2), device, joint=joint, appearance=False)
    planar_difference = float(np.abs(physical.plane - expected_plane[selected]).max())
    residual = float(np.abs(physical.gated["combined"]).max())
    if joint:
        residual = max(residual, float(np.abs(physical.ungated).max()))
    if planar_difference > 2e-5 or residual > 2e-5:
        raise ValueError("The explicitly projected point maps did not preserve the planar control")
    return dict(sample_pairs=len(selected), plane_feature_max_abs_difference=planar_difference,
                geometric_feature_max_abs=residual)
