"""Cross-view correspondence between textured patches on a reconstructed surface.

Local measurements use only connected raster neighbors of the camera-frame
point map. Chord lengths are scaled by each frame's median surface edge, and
the remaining measurements are ratios or angles within one surface. This
avoids requiring a common camera frame or a pose registration.

The assignment has a dustbin on each side so a patch can remain unmatched.
Part probabilities are a soft prior shared by all modes. The planar control
replaces the points with constant-depth raster rays and the normals with one
axis. The texture control removes shape similarity. Anchor locations and
their transport capacities are derived from RGB and held fixed in all modes.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


MODES = ("aligned", "planar", "texture")
FEATURE_NAMES = (
    "smaller_surface_coverage",
    "joint_surface_coverage",
    "matched_texture",
    "matched_semantics",
    "matched_shape",
    "shape_preference",
    "matched_shape_support",
    "texture_preference",
)

_HEIGHT, _WIDTH = 16, 8
_SITES = _HEIGHT * _WIDTH
_ANCHORS = _SITES // 4
_MIN_FOREGROUND = 0.12
_TEMPERATURE = 0.07
_SINKHORN_STEPS = 16
_FRAME_CHUNK = 512
_PAIR_CHUNK = 256
_EPS = 1e-8


def _mean(value: Tensor, weight: Tensor, dim: int | tuple[int, ...]) -> Tensor:
    return (value * weight).sum(dim) / weight.sum(dim).clamp_min(_EPS)


def _surface_descriptors(
    xyz: Tensor, normals: Tensor, valid: Tensor, foreground: Tensor, *, planar: bool
) -> tuple[Tensor, Tensor]:
    """Measure 3D chord length, normal variation and two-edge path bending."""
    sites = torch.arange(_SITES, device=xyz.device)
    row = sites // _WIDTH
    col = sites % _WIDTH
    step = sites.new_tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])
    next_row = row[:, None] + step[:, 0]
    next_col = col[:, None] + step[:, 1]
    in_grid = (next_row >= 0) & (next_row < _HEIGHT) & (next_col >= 0) & (next_col < _WIDTH)
    neighbors = (next_row * _WIDTH + next_col).clamp(0, _SITES - 1)

    points = xyz.float()
    valid = valid & torch.isfinite(points).all(-1) & (foreground >= _MIN_FOREGROUND)
    points = torch.where(valid[..., None], points.clamp(-1e10, 1e10), 0.0)
    normals = normals.float()
    normal_valid = torch.isfinite(normals).all(-1) & (normals.norm(dim=-1) > 1e-5)
    if planar:
        # On this regular, square-cell raster these are the constant-depth
        # camera rays up to a common translation and scale.
        points = torch.stack((col, row, torch.ones_like(row)), dim=-1).float()[None].expand_as(points)
        normals = normals.new_tensor([0.0, 0.0, 1.0]).expand_as(points)
    normals = F.normalize(torch.where(normal_valid[..., None], normals, 0.0), dim=-1)

    chord = points[:, neighbors] - points[:, :, None, :]
    length = chord.norm(dim=-1)
    present = in_grid & valid[..., None] & valid[:, neighbors] & (length > _EPS)
    typical_length = length.masked_fill(~present, torch.nan).flatten(1).nanmedian(dim=-1).values
    typical_length = typical_length.nan_to_num(nan=1.0).clamp_min(_EPS)
    radius = length / typical_length[:, None, None]
    both_normals = normal_valid[..., None] & normal_valid[:, neighbors]
    normal_cosine = (normals[:, :, None, :] * normals[:, neighbors]).sum(-1).abs().clamp(0.0, 1.0)
    # The link breaks across a distant or sharply discordant reconstructed edge.
    connected = present & (radius <= 2.75) & (~both_normals | (normal_cosine >= 0.45))
    edge_weights = connected * (foreground[..., None] * foreground[:, neighbors]).sqrt()
    normal_weights = edge_weights * both_normals

    log_radius = radius.clamp(0.15, 2.75).log()
    mean_radius = _mean(log_radius, edge_weights, -1)
    radius_variance = _mean((log_radius - mean_radius[..., None]).square(), edge_weights, -1)
    normal_bend = _mean(1.0 - normal_cosine, normal_weights, -1)
    direction = chord / length[..., None].clamp_min(_EPS)
    start_rise = (direction * normals[:, :, None, :]).sum(-1).abs()
    end_rise = (direction * normals[:, neighbors]).sum(-1).abs()
    normal_rise = _mean(0.5 * (start_rise + end_rise), normal_weights, -1)

    # Only continue a walk where both raster edges survive the 3D connectivity check.
    direction_id = torch.arange(len(step), device=xyz.device)
    far_sites = neighbors[neighbors, direction_id]
    path_length = length + length[:, neighbors, direction_id]
    far_chord = (points[:, far_sites] - points[:, :, None, :]).norm(dim=-1)
    path_weights = edge_weights * edge_weights[:, neighbors, direction_id]
    path_bend = _mean(1.0 - (far_chord / path_length.clamp_min(_EPS)).clamp(0.0, 1.0), path_weights, -1)

    shape = torch.stack((mean_radius, radius_variance.sqrt(), normal_bend, normal_rise, path_bend), -1)
    shape = shape / shape.new_tensor([0.45, 0.30, 0.14, 0.22, 0.055])
    edges = (connected.sum(-1) / 3.0).clamp_max(1.0)
    normals = ((connected & both_normals).sum(-1) / 3.0).clamp_max(1.0)
    paths = ((path_weights > 0).sum(-1) / 2.0).clamp_max(1.0)
    support = torch.stack((edges, edges, normals, normals, paths), -1)
    return shape, support


def _bank_chunk(
    tokens: Tensor, masks: Tensor, xyz: Tensor, normals: Tensor, valid: Tensor, mode: str, include_sites: bool
) -> dict[str, Tensor]:
    parts = masks.transpose(1, 2).float().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
    foreground = parts.sum(-1).clamp_max(1.0)
    has_texture = torch.isfinite(tokens).all(-1) & (tokens.abs().amax(-1) > 1e-6)
    capacity = foreground * (has_texture & (foreground >= _MIN_FOREGROUND))
    tiles = torch.arange(_SITES, device=tokens.device).reshape(_HEIGHT // 2, 2, _WIDTH // 2, 2)
    tiles = tiles.permute(0, 2, 1, 3).reshape(_ANCHORS, 4)
    within_tile = capacity[:, tiles].argmax(dim=-1, keepdim=True)
    anchors = tiles.expand(len(tokens), -1, -1).gather(-1, within_tile).squeeze(-1)
    frames = torch.arange(len(tokens), device=tokens.device)[:, None]

    texture = tokens[frames, anchors].float().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    texture = F.normalize(texture.clamp(-1e10, 1e10), dim=-1)
    head, arm_left, arm_right, torso, leg_left, leg_right, foot_left, foot_right = parts[frames, anchors].unbind(-1)
    # The same arm/leg/foot family can appear on either side across views.
    semantic = torch.stack((head, torso, arm_left + arm_right, leg_left + leg_right, foot_left + foot_right), -1)
    semantic = F.normalize(semantic, p=1, dim=-1).sqrt()

    if mode == "texture":
        shape = support = texture.new_zeros((len(tokens), _ANCHORS, 5))
    else:
        descriptors, observed = _surface_descriptors(xyz, normals, valid, foreground, planar=mode == "planar")
        shape, support = descriptors[frames, anchors], observed[frames, anchors]

    bank = {
        "texture": texture.half(),
        "semantic": semantic.half(),
        "capacity": (capacity[frames, anchors] / _ANCHORS).half(),
        "shape": shape.half(),
        "shape_support": support.half(),
    }
    if include_sites:
        bank["sites"] = anchors
    return bank


@torch.no_grad()
def build_bank(
    tokens: Tensor, masks: Tensor, xyz: Tensor, normals: Tensor, valid: Tensor, *,
    mode: str = "aligned", include_sites: bool = False
) -> dict[str, Tensor]:
    """Compress 16×8 RGB and geometry grids to 32 anchors independently per image.

    The tensors have shapes (N, 128, 96), (N, 8, 128), (N, 128, 3),
    (N, 128, 3), and (N, 128), respectively. Inputs share a device. Each
    returned tensor has leading dimension N and can be concatenated by key.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown surface matching mode {mode!r}")
    count = len(tokens)
    inputs = (tokens, masks, xyz, normals, valid)
    shapes = ((count, _SITES, 96), (count, 8, _SITES), (count, _SITES, 3), (count, _SITES, 3), (count, _SITES))
    if any(tensor.shape != shape for tensor, shape in zip(inputs, shapes)):
        raise ValueError(f"Expected input shapes {shapes} for matching on a 16×8 grid")
    if any(tensor.device != tokens.device for tensor in inputs):
        raise ValueError("Surface matching inputs must share a device")
    inputs = (tokens, masks, xyz, normals, valid.bool())
    if count <= _FRAME_CHUNK:
        return _bank_chunk(*inputs, mode=mode, include_sites=include_sites)

    bank = {}
    for start in range(0, count, _FRAME_CHUNK):
        end = min(start + _FRAME_CHUNK, count)
        chunk = _bank_chunk(*(tensor[start:end] for tensor in inputs), mode=mode, include_sites=include_sites)
        if start == 0:
            bank = {name: tensor.new_empty((count, *tensor.shape[1:])) for name, tensor in chunk.items()}
        for name, tensor in chunk.items():
            bank[name][start:end] = tensor
    return bank


def _shape_similarity(left: dict[str, Tensor], right: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    joint_support = (left["shape_support"][:, :, None, :] * right["shape_support"][:, None, :, :]).sqrt()
    difference = left["shape"][:, :, None, :] - right["shape"][:, None, :, :]
    similarity = torch.exp(-0.5 * _mean(difference.square().clamp_max(25.0), joint_support, -1))
    support = joint_support.mean(-1)
    # Center the shape contribution per row and column. Uniformly easy shape
    # matches should not make the solver accept more real-to-real assignments.
    row_average = _mean(similarity, support * right["capacity"][:, None, :], -1)
    col_average = _mean(similarity, support * left["capacity"][:, :, None], -2)
    preference = support * (similarity - 0.5 * (row_average[:, :, None] + col_average[:, None, :]))
    return similarity, support, preference


def _partial_transport(
    profit: Tensor, capacity_left: Tensor, capacity_right: Tensor, *, balanced: bool = False
) -> Tensor:
    """Solve entropy-regularized matching with a reservoir for unmatched mass."""
    left_mass = capacity_left.sum(-1, keepdim=True)
    right_mass = capacity_right.sum(-1, keepdim=True)
    if balanced:
        # Force both banks to consume the entirety of their shared mass.
        common = torch.minimum(left_mass, right_mass)
        supply = (capacity_left * (common / left_mass.clamp_min(_EPS)))[..., None]
        demand = (capacity_right * (common / right_mass.clamp_min(_EPS)))[..., None]
        kernel = profit.div(_TEMPERATURE).exp()
    else:
        supply = torch.cat((capacity_left, right_mass), dim=-1)[..., None]
        demand = torch.cat((capacity_right, left_mass), dim=-1)[..., None]
        kernel = F.pad(profit, (0, 1, 0, 1)).div(_TEMPERATURE).exp()
    kernel_t = kernel.transpose(-1, -2).contiguous()
    scale_right = torch.ones_like(demand)
    for _ in range(_SINKHORN_STEPS):
        scale_left = supply / torch.bmm(kernel, scale_right).clamp_min(1e-12)
        scale_right = demand / torch.bmm(kernel_t, scale_left).clamp_min(1e-12)
    plan = (kernel * scale_left) * scale_right.transpose(-1, -2)
    if not balanced:
        plan = plan[:, :-1, :-1]

    # Preserve upper bounds on both capacities even if the iterations stop
    # before convergence. The reservoirs can always hold the slack.
    row_clip = (capacity_left / plan.sum(-1).clamp_min(_EPS)).clamp_max(1.0)
    col_clip = (capacity_right / plan.sum(-2).clamp_min(_EPS)).clamp_max(1.0)
    return plan * row_clip[:, :, None] * col_clip[:, None, :]


def _pair_features_chunk(bank: dict[str, Tensor], pairs: Tensor, balanced: bool) -> Tensor:
    first, second = pairs.sort(dim=-1).values.unbind(-1)
    left = {name: tensor.index_select(0, first).float() for name, tensor in bank.items()}
    right = {name: tensor.index_select(0, second).float() for name, tensor in bank.items()}
    texture = torch.bmm(left["texture"], right["texture"].transpose(-1, -2)).clamp(-1.0, 1.0)
    semantics = torch.bmm(left["semantic"], right["semantic"].transpose(-1, -2)).clamp(0.0, 1.0)
    shape, shape_support, shape_preference = _shape_similarity(left, right)
    # Zero profit is the cost of routing a candidate through the dustbins.
    profit = texture - 0.52 + 0.12 * (semantics - 0.5) + 0.40 * shape_preference
    capacity_left, capacity_right = left["capacity"], right["capacity"]
    plan = _partial_transport(profit, capacity_left, capacity_right, balanced=balanced)
    real_mass = plan.sum((-2, -1))
    available_left, available_right = capacity_left.sum(-1), capacity_right.sum(-1)
    coverage_smaller = (real_mass / torch.minimum(available_left, available_right).clamp_min(_EPS)).clamp(0.0, 1.0)
    coverage_joint = (2.0 * real_mass / (available_left + available_right).clamp_min(_EPS)).clamp(0.0, 1.0)
    matched_texture = _mean(texture, plan, (-2, -1))
    independent = capacity_left[:, :, None] * capacity_right[:, None, :]
    texture_preference = (matched_texture - _mean(texture, independent, (-2, -1))) * (real_mass > _EPS)
    return torch.stack((
        coverage_smaller,
        coverage_joint,
        matched_texture,
        _mean(semantics, plan, (-2, -1)),
        _mean(shape, plan * shape_support, (-2, -1)),
        _mean(shape_preference, plan, (-2, -1)),
        _mean(shape_support, plan, (-2, -1)),
        texture_preference,
    ), dim=-1)


@torch.no_grad()
def pair_features(bank: dict[str, Tensor], pairs: Tensor, *, balanced: bool = False) -> Tensor:
    """Summarize symmetric matching evidence for long (P, 2) image index pairs.

    The float32 output follows FEATURE_NAMES. Coverage is relative to the
    smaller patch capacity or to the combined capacity. Means are conditional
    on real-to-real transport, and the shape mean also requires shape support.
    Preference compares corresponding patches with the available alternatives.
    Unsupported means are zero. The bank and result share a device.
    """
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
        raise ValueError("Expected long image index pairs with shape (P, 2)")
    device = bank["texture"].device
    result = torch.empty((len(pairs), len(FEATURE_NAMES)), dtype=torch.float32, device=device)
    with torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, len(pairs), _PAIR_CHUNK):
            end = min(start + _PAIR_CHUNK, len(pairs))
            result[start:end] = _pair_features_chunk(bank, pairs[start:end].to(device), balanced)
    return result
