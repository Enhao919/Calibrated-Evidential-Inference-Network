"""Match visible body parts using locally detrended dense depth and frozen RGB tokens."""

import numpy as np
import torch
from torch.nn import functional as F


GRID = (16, 8)
FAMILIES = ("head", "torso", "arms", "legs", "feet")
ANCHORS = 8
DEPTH_PERMUTATION_SEED = 15731
DEPTH_RESIDUAL_SCALE = .074
LOCAL_EDGE_SCALE = .060
FRAME_BATCH = 384
PAIR_BATCH = 1024
EPS = 1e-6
FEATURE_NAMES = tuple(f"{family}_{name}" for name in ("distance", "token_agreement", "support") for family in FAMILIES) + (
    "foreground_distance", "global_distance", "joint_visible_capacity", "depth_trust",
    "robust_distance_residual", "part_distance_spread",
)


def _fuse_parts(x):
    h, al, ar, t, ll, lr, fl, fr = x.unbind(1)
    return torch.stack((h, t, al + ar, ll + lr, fl + fr), dim=1)


def _coordinates(device):
    h, w = GRID
    sites = torch.arange(h * w, device=device)
    r, c = sites // w, sites % w
    design = torch.stack((torch.ones_like(r), (r + .5) / h - .5, (c + .5) / w - .5), dim=1).float()
    offsets = torch.tensor(((-1, 0), (0, -1), (0, 1), (1, 0)), device=device)
    nr, nc = r[:, None] + offsets[:, 0], c[:, None] + offsets[:, 1]
    valid = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
    return design, nr.clamp(0, h - 1) * w + nc.clamp(0, w - 1), valid


def _indices(mask, neighbors, valid):
    nearby = (mask[:, :, neighbors] * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    confidence = mask * (.40 + .60 * nearby.sqrt())
    value, sites = confidence.topk(ANCHORS, dim=2)
    capacity = torch.where(value >= .06, value / ANCHORS, 0.)
    return sites, capacity


def _local_depth(z, reliability, mask, coords, neighbors, valid, sites):
    log_depth = z.float().clamp_min(EPS).log()
    target = log_depth[:, None, :].expand_as(mask)
    initial = mask * (.45 + .55 * reliability[:, None, :])
    weight = initial
    identity = torch.eye(3, device=z.device)
    # The two fixed robust updates downweight a nearer occluder without changing the mask support.
    for _ in range(2):
        cov = torch.einsum("nps,si,sj->npij", weight, coords, coords)
        location = torch.einsum("nps,nps,si->npi", target, weight, coords)
        estimate = torch.linalg.solve(cov + .002 * identity, location[..., None]).squeeze(-1)
        residual = target - torch.einsum("si,npi->nps", coords, estimate)
        weight = initial / (1 + (residual / .10).square())
    local_weight = mask[:, :, neighbors] * valid
    average = (residual[:, :, neighbors] * local_weight).sum(-1) / local_weight.sum(-1).clamp_min(EPS)
    roughness = (residual - average).abs()
    residual = residual.gather(2, sites).clamp(-.25, .25)
    roughness = roughness.gather(2, sites).clamp(0, .25)
    return torch.stack((residual, roughness), dim=-1)


@torch.inference_mode()
def build(rgb, depth, device, *, donors=None):
    tokens, parts = rgb["tokens"], rgb["masks"]
    xyz = depth["fused_xyz"]
    sites = GRID[0] * GRID[1]
    if tokens.shape[1] != sites or parts.shape != (len(tokens), 8, sites) or xyz.shape != (len(tokens), sites, 3):
        raise ValueError("Expected matching 16×8 token, part and depth rasters")
    coords, neighbors, valid = _coordinates(device)
    shape_keys = ("aligned", "donor", "permuted") if donors is not None else ("aligned",)
    prefix = (len(tokens), len(FAMILIES), ANCHORS)
    bank = {name: torch.empty((*prefix, 2), device=device, dtype=torch.float16) for name in shape_keys}
    bank.update(rgb=torch.empty((*prefix, tokens.shape[-1]), device=device, dtype=torch.float16),
                capacity=torch.empty(prefix, device=device, dtype=torch.float32),
                quality=torch.empty(prefix, device=device, dtype=torch.float32))
    generator = torch.Generator(device="cpu").manual_seed(DEPTH_PERMUTATION_SEED)
    max_flat = 0.
    for start in range(0, len(tokens), FRAME_BATCH):
        sl = slice(start, start + FRAME_BATCH)
        mask = _fuse_parts(parts[sl].to(device=device, dtype=torch.float32)).clamp(0, 1)
        text = F.normalize(tokens[sl].to(device=device, dtype=torch.float32), dim=-1)
        quality = depth["reliability"][sl].to(device=device, dtype=torch.float32).clamp(0, 1)
        selected, capacity = _indices(mask, neighbors, valid)
        frame = torch.arange(len(mask), device=device)[:, None, None]
        bank["rgb"][sl] = text[frame, selected]
        bank["capacity"][sl] = capacity
        bank["quality"][sl] = quality[frame, selected]
        points = xyz[sl].to(device)
        z = points[..., 2]
        depths = {"aligned": z}
        if donors is not None:
            depths["donor"] = xyz[donors[sl], :, 2].to(device)
            permutation = torch.rand(z.shape, generator=generator).argsort(1).to(device)
            depths["permuted"] = z.gather(1, permutation)
        for key, field in depths.items():
            bank[key][sl] = _local_depth(field, quality, mask, coords, neighbors, valid, selected)
        if start == 0:
            physical_plane = points / points[..., 2:3]
            flat = _local_depth(physical_plane[..., 2], quality, mask, coords, neighbors, valid, selected)
            max_flat = float(flat.abs().max().cpu())
    if max_flat != 0:
        raise ValueError("Physical projection must produce exactly zero local depth structure")
    return bank, dict(physical_flat_max_abs=max_flat, physical_projection_images=min(len(tokens), FRAME_BATCH))


def _part_distances(native, a, b):
    d = (native["parts"][a] - native["parts"][b]).norm(dim=-1)
    weight = native["visibility"][a] * native["visibility"][b]
    supported = _fuse_parts(weight)
    numerator = _fuse_parts(d * weight)
    foreground = (native["foreground"][a] - native["foreground"][b]).norm(dim=-1)
    whole = (native["global"][a] - native["global"][b]).norm(dim=-1)
    part = torch.where(supported > EPS, numerator / supported.clamp_min(EPS), foreground[:, None])
    return part, supported, foreground, whole


def _local_plan(texture, capacity_left, capacity_right, penalty):
    kernel = ((texture - .50 - penalty) / .11).exp()
    mass = capacity_left[..., None] * capacity_right[:, :, None, :]
    left = (kernel * capacity_right[:, :, None, :]).sum(3, keepdim=True)
    right = (kernel * capacity_left[..., None]).sum(2, keepdim=True)
    # Independent dustbins avoid forcing a match for an occluded or unsupported patch.
    return kernel * mass / ((1 + left) * (1 + right)).sqrt()


def _depth_penalty(value, left, right, confidence):
    a, b = value[left].float(), value[right].float()
    delta = (a[:, :, :, None, :] - b[:, :, None, :, :]).abs()
    rel = delta[..., 0] / DEPTH_RESIDUAL_SCALE
    rough = delta[..., 1] / LOCAL_EDGE_SCALE
    return .28 * confidence * (1 - torch.exp(-.65 * rel - .35 * rough))


def _measure(plan, texture, cap_a, cap_b, part, vis, fg, whole, native, depth_trust):
    mass = plan.sum((2, 3))
    available = cap_a.sum(2) * cap_b.sum(2)
    support = (mass / available.clamp_min(EPS)).clamp(0, 1)
    matched = (plan * texture).sum((2, 3)) / mass.clamp_min(EPS)
    mapped = (2 - 2 * matched).clamp_min(0).sqrt()
    visible = (vis > EPS).float()
    eligible = visible * available.sqrt()
    # Use the frozen BPBreID distance as fallback when two views have little corresponding support.
    base = .78 * part + .22 * mapped
    weights = eligible * support.sqrt() * torch.exp(-1.4 * (part - fg[:, None]).clamp(0, 1))
    mixed = (weights * base).sum(1) / weights.sum(1).clamp_min(EPS)
    trust = ((eligible * support).sum(1) / .45).clamp(0, 1)
    residual = trust * (.85 * mixed + .15 * fg - native)
    mean = (part * visible).sum(1) / visible.sum(1).clamp_min(1.)
    spread = ((part - mean[:, None]).abs() * visible).sum(1) / visible.sum(1).clamp_min(1.)
    return torch.cat((base * weights.sqrt(), matched * eligible, support * eligible,
                      fg[:, None], whole[:, None], eligible.sum(1)[:, None], depth_trust[:, None],
                      residual[:, None], spread[:, None]), dim=1)


@torch.inference_mode()
def measure(rgb, bank, pair_indices, native_edges, device):
    keys = ("global", "foreground", "parts")
    native = {key: F.normalize(rgb[key].to(device=device, dtype=torch.float32), dim=-1) for key in keys}
    native["visibility"] = rgb["visibility"].to(device=device, dtype=torch.float32)
    geometry = {key: value for key, value in bank.items() if key in ("aligned", "donor", "permuted")}
    names = ("plane", *geometry)
    out = {name: np.empty((len(pair_indices), len(FEATURE_NAMES)), dtype=np.float32) for name in names}
    for start in range(0, len(pair_indices), PAIR_BATCH):
        sl = slice(start, start + PAIR_BATCH)
        a, b = torch.as_tensor(pair_indices[sl], device=device).unbind(1)
        part, vis, fg, whole = _part_distances(native, a, b)
        anchor_a, anchor_b = bank["rgb"][a].float(), bank["rgb"][b].float()
        texture = torch.matmul(anchor_a, anchor_b.transpose(-2, -1)).clamp(-1, 1)
        cap_a, cap_b = bank["capacity"][a], bank["capacity"][b]
        quality_a, quality_b = bank["quality"][a], bank["quality"][b]
        confidence = (quality_a[..., None] * quality_b[:, :, None, :]).sqrt()
        ma, mb = cap_a.sum(2), cap_b.sum(2)
        qa = (cap_a * quality_a).sum(2) / ma.clamp_min(EPS)
        qb = (cap_b * quality_b).sum(2) / mb.clamp_min(EPS)
        eligible = (vis > EPS) * (ma * mb).sqrt()
        support_count = (eligible > .10).sum(1).float()
        reliability = (eligible * (qa * qb).sqrt()).sum(1)
        trust = (reliability / .80).clamp(0, 1) * ((support_count - .50) / 2.).clamp(0, 1)
        reference = torch.as_tensor(native_edges[sl], device=device)
        costs = {"plane": 0., **{key: _depth_penalty(value, a, b, confidence) for key, value in geometry.items()}}
        for name, cost in costs.items():
            plan = _local_plan(texture, cap_a, cap_b, cost)
            out[name][sl] = _measure(plan, texture, cap_a, cap_b, part, vis, fg, whole, reference, trust).cpu().numpy()
    if not all(np.isfinite(x).all() for x in out.values()):
        raise ValueError("Nonfinite local depth and appearance evidence")
    return out
