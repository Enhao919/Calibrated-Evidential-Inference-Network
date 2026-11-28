"""Build depth-connected token prototypes with matched planar capacity."""

import numpy as np
import torch
from torch.nn import functional as F


PARTS = ("head", "torso", "arms", "legs", "feet")
FEATURE_NAMES = tuple(f"{part}_visible_cosine" for part in PARTS) + (
    "shared_mean_cosine", "best_two_cosine", "shared_mean_euclidean",
)
GRID = (16, 8)
RESTART_STEPS = 4
LOG_DEPTH_SCALE = .072
PERMUTATION_SEED = 25123
CHUNK = 384
EPS = 1e-6


def _neighbors(device):
    nr, nc = GRID
    nodes = torch.arange(nr * nc, device=device)
    dr, dc = torch.tensor(((-1, 0), (0, -1), (0, 1), (1, 0)), device=device).unbind(1)
    y, x = nodes[:, None] // nc + dr, nodes[:, None] % nc + dc
    valid = (y >= 0) & (y < nr) & (x >= 0) & (x < nc)
    return (y.clamp(0, nr - 1) * nc + x.clamp(0, nc - 1)), valid


def _merge_parts(values, combine):
    head, arm_l, arm_r, torso, leg_l, leg_r, foot_l, foot_r = values.unbind(1)
    return torch.stack((head, torso, combine(arm_l, arm_r), combine(leg_l, leg_r), combine(foot_l, foot_r)), 1)


def _affinity(tokens, masks, neighbors, valid):
    texture = (tokens[:, :, None, :] * tokens[:, neighbors]).sum(-1).clamp(-1, 1)
    texture = .2 + .8 * torch.sigmoid((texture - .55) / .14)
    aff = masks[:, :, neighbors].sqrt() * (texture * valid)[:, None, :, :]
    denominator = aff.sum(-1, keepdim=True).clamp_min(EPS)
    # Seed pixels require both a confident mask and local support of that part.
    nearby = (masks[:, :, neighbors] * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    confidence = masks * (.4 + .6 * nearby.sqrt())
    cutoff = .45 * confidence.amax(-1, keepdim=True)
    seeds = (confidence - cutoff).clamp_min(0).square()
    seeds = seeds / seeds.sum(-1, keepdim=True).clamp_min(EPS)
    return aff / denominator, seeds


def _depth_gate(z, reliability, neighbors):
    z = z.clamp_min(EPS).log()
    change = (z[:, :, None] - z[:, neighbors]).abs()
    quality = (reliability[:, :, None] * reliability[:, neighbors]).sqrt()
    mismatch = 1 - torch.exp(-(change / LOG_DEPTH_SCALE).square())
    return 1 - (.28 + .60 * quality) * mismatch


def _prototype(tokens, masks, affinity, seeds, neighbors, gate):
    mass = masks.sum(-1, keepdim=True)
    weights = seeds
    transition = affinity * gate
    for _ in range(RESTART_STEPS):
        transferred = (weights[:, :, neighbors] * transition).sum(-1)
        weights = .23 * seeds + .77 * masks.sqrt() * transferred
    total = weights.sum(-1, keepdim=True)
    pooled = torch.where(total > EPS, weights * (mass / total.clamp_min(EPS)), masks)
    combined = .22 * masks + .78 * pooled
    gathered = F.normalize(torch.bmm(combined, tokens), dim=-1)
    error = (combined.sum(-1) - mass.squeeze(-1)).abs().max()
    return gathered, error


@torch.inference_mode()
def build(rgb, depth, device, *, donors=None):
    n = len(rgb["tokens"])
    points = depth["fused_xyz"]
    if points.shape != (n, GRID[0] * GRID[1], 3):
        raise ValueError("Registered fused depth and 16×8 token raster are required")
    neighbors, valid = _neighbors(device)
    names = ("real", "plane", "donor", "permuted") if donors is not None else ("real", "plane")
    dims = (n, len(PARTS), rgb["tokens"].shape[-1])
    result = {key: torch.empty(dims, dtype=torch.float16, device=device) for key in names}
    result["confidence"] = torch.empty(dims[:2], dtype=torch.float32, device=device)
    max_capacity_error = torch.zeros((), device=device)
    random = torch.Generator(device="cpu").manual_seed(PERMUTATION_SEED)
    for left in range(0, n, CHUNK):
        block = slice(left, left + CHUNK)
        token = F.normalize(rgb["tokens"][block].to(device=device, dtype=torch.float32), dim=-1)
        masks = _merge_parts(rgb["masks"][block].to(device=device, dtype=torch.float32), torch.add).clamp(0, 1)
        visible = _merge_parts(rgb["visibility"][block].to(device=device, dtype=torch.float32), torch.maximum).clamp(0, 1)
        mass = masks.sum(-1)
        result["confidence"][block] = (.25 + .75 * visible) * mass / (mass + 3.)
        affinity, seeds = _affinity(token, masks, neighbors, valid)
        reference = points[block, :, 2].to(device)
        reliability = depth["reliability"][block].to(device).clamp(0, 1)
        gates = {"plane": 1., "real": _depth_gate(reference, reliability, neighbors)[:, None]}
        if donors is not None:
            misplaced = points[donors[block], :, 2].to(device)
            indices = torch.rand(reference.shape, generator=random).argsort(-1).to(device)
            permuted = reference.gather(1, indices)
            gates["donor"] = _depth_gate(misplaced, reliability, neighbors)[:, None]
            gates["permuted"] = _depth_gate(permuted, reliability, neighbors)[:, None]
        for name, gate in gates.items():
            prototype, error = _prototype(token, masks, affinity, seeds, neighbors, gate)
            result[name][block] = prototype
            max_capacity_error = torch.maximum(max_capacity_error, error)
    error = float(max_capacity_error.cpu())
    if not np.isfinite(error) or error > .0002:
        raise ValueError("The geometric and planar pooling arms must share per-part capacity")
    return result, error


def _summary(prototypes, a, b, weight):
    left, right = prototypes[a].float(), prototypes[b].float()
    cosine = (left * right).sum(2).clamp(-1, 1)
    shared = weight.sum(1).clamp_min(EPS)
    mean = (weight * cosine).sum(1) / shared
    euclidean = (weight * (2. - 2. * cosine).clamp_min(0).sqrt()).sum(1) / shared
    best = cosine.masked_fill(weight < .025, -2.).topk(2, dim=1).values
    use = best > -2.
    best_value = (best * use).sum(1) / use.sum(1).clamp_min(1)
    best_value = torch.where(use.any(1), best_value, mean)
    return torch.cat((cosine * weight.sqrt(), mean[:, None], best_value[:, None], euclidean[:, None]), 1)


@torch.inference_mode()
def pairs(bank, pair_indices):
    confidence = bank["confidence"]
    part_banks = {name: value for name, value in bank.items() if name != "confidence"}
    result = {name: np.empty((len(pair_indices), len(FEATURE_NAMES)), dtype=np.float32) for name in part_banks}
    device = confidence.device
    for i in range(0, len(pair_indices), 8192):
        region = slice(i, i + 8192)
        a, b = torch.as_tensor(pair_indices[region], device=device).unbind(1)
        weight = confidence[a] * confidence[b]
        for name, prototypes in part_banks.items():
            result[name][region] = _summary(prototypes, a, b, weight).cpu().numpy()
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite pooled appearance features")
    return result


def audit(rgb, depth, bank, capacity_error, device):
    selected = np.linspace(0, len(rgb["tokens"]) - 1, min(len(rgb["tokens"]), 512), dtype=np.int64)
    image = {key: rgb[key][selected] for key in ("tokens", "masks", "visibility")}
    geom = {key: depth[key][selected] for key in ("fused_xyz", "reliability")}
    xyz = geom["fused_xyz"]
    geom["fused_xyz"] = xyz / xyz[..., 2:3]
    plane, _ = build(image, geom, device)
    flat_difference = float((plane["real"].float() - plane["plane"].float()).abs().max().cpu())
    if flat_difference != 0:
        raise ValueError("Explicit unit-depth projection changed the fitted plane descriptor")
    norm = (bank["real"].float() - bank["plane"].float()).norm(dim=-1).cpu().numpy()
    distractor = (bank["real"].float() - bank["donor"].float()).norm(dim=-1).cpu().numpy()
    supported = bank["confidence"].cpu().numpy() > .03
    if not np.any(norm[supported]) or not np.any(distractor[supported]):
        raise ValueError("Depth did not modify the real and counterfactual visual prototypes")
    return dict(physical_plane_images=len(selected), physical_plane_descriptor_max_abs=flat_difference,
                fixed_part_capacity_max_abs=capacity_error,
                real_vs_plane_descriptor_norm_quantiles=np.percentile(norm[supported], (10, 50, 90)).tolist(),
                real_vs_donor_descriptor_norm_quantiles=np.percentile(distractor[supported], (10, 50, 90)).tolist())
