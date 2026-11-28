"""Fill missing surface prototypes from trusted same-camera crops."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .camera_prior import MARKET_CAMERA_FRAME, camera_time
from . import surface_pool_features as v3


MAX_STEPS = 3
MAX_NEIGHBORS = 4
MIN_LINK_PRECISION = .992
NATIVE_FAMILIES = (0, 2, 2, 1, 3, 3, 4, 4)
FEATURE_NAMES = ("native_completed_delta", "native_part_delta", "prototype_completed_delta",
                 "best_prototype_delta", "joint_native_visibility_gain", "joint_prototype_visibility_gain")
EPS = 1e-6


def _metadata(rows, dataset):
    cameras, frames = camera_time(rows, dataset)
    if dataset == "market":
        sequences = np.array([int(MARKET_CAMERA_FRAME.fullmatch(Path(row.path).name.partition("_")[2])[2])
                              for row in rows], dtype=np.int32)
    else:
        sequences = np.zeros(len(rows), dtype=np.int32)
    return cameras, sequences, frames


def cadence(rows, dataset):
    if any(Path(row.path).parent.name != "bounding_box_train" for row in rows):
        raise ValueError("Frame cadence supervision must come from the original training folder")
    cameras, sequences, times = _metadata(rows, dataset)
    tracks = defaultdict(list)
    for row, cam, stream, frame in zip(rows, cameras, sequences, times, strict=True):
        tracks[row.pid, cam, stream].append(frame)
    hist = Counter()
    for frames in tracks.values():
        gaps = np.diff(np.unique(frames))
        hist.update(gaps[(gaps > 0) & (gaps <= 600)].tolist())
    if not hist:
        raise ValueError("Original training identities do not expose same-camera frame cadence")
    return min(hist, key=lambda gap: (-hist[gap], gap)), dict(hist.most_common(8))


def temporal_pairs(rows, dataset, frame_step, gallery_start):
    cameras, sequences, time = _metadata(rows, dataset)
    index = defaultdict(list)
    for i in range(gallery_start, len(rows)):
        index[cameras[i], sequences[i], time[i]].append(i)
    pairs, gaps = [], []
    for anchor, (cam, stream, t) in enumerate(zip(cameras, sequences, time, strict=True)):
        for step in range(1, MAX_STEPS + 1):
            for offset in (-step, step):
                attached = index.get((cam, stream, t + offset * frame_step), ())
                pairs.extend((anchor, source) for source in attached)
                gaps.extend([step] * len(attached))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), np.asarray(gaps, dtype=np.int8)


def _native(rgb, device):
    result = {key: F.normalize(rgb[key].to(device=device, dtype=torch.float32), dim=-1)
              for key in ("global", "foreground", "parts")}
    result["visibility"] = rgb["visibility"].to(device=device, dtype=torch.float32).clamp(0, 1)
    return result


def _native_distance(native, a, b, parts, visible):
    fg = (native["foreground"][a] - native["foreground"][b]).norm(dim=-1)
    d = (parts[a].float() - parts[b].float()).norm(dim=-1)
    joint = visible[a] * visible[b]
    mass = joint.sum(1)
    local = (joint * d).sum(1)
    return (local + fg) / (mass + 1), torch.where(mass > EPS, local / mass.clamp_min(EPS), fg), fg, mass


@torch.inference_mode()
def link_distances(native, pairs, steps, device):
    result = np.empty(len(pairs), dtype=np.float32)
    for start in range(0, len(pairs), 2048):
        block = slice(start, start + 2048)
        a, b = torch.as_tensor(pairs[block], device=device).unbind(1)
        _, d, fg, _ = _native_distance(native, a, b, native["parts"], native["visibility"])
        whole = (native["global"][a] - native["global"][b]).norm(dim=-1)
        result[block] = (.44 * whole + .36 * fg + .20 * d).cpu().numpy() + .030 * (steps[block] - 1)
    return result


def fit_links(rows, distance, pairs):
    if len(pairs) == 0 or any(Path(row.path).parent.name != "bounding_box_train" for row in rows):
        raise ValueError("The trusted link threshold needs original fitting identities and temporal pairs")
    pids = np.array([row.pid for row in rows])
    genuine = pids[pairs[:, 0]] == pids[pairs[:, 1]]
    ordered = np.argsort(distance, kind="stable")
    chosen = np.cumsum(genuine[ordered])
    lengths = np.arange(1, len(ordered) + 1)
    eligible = np.r_[distance[ordered][1:] != distance[ordered][:-1], True]
    safe = np.flatnonzero(eligible & (chosen / lengths >= MIN_LINK_PRECISION) & (chosen >= 32))
    if not len(safe):
        raise ValueError("Original training links have insufficient trusted same-camera support")
    end = safe[-1]
    threshold = float(distance[ordered[end]])
    return threshold, dict(candidate_links=len(pairs), accepted_links=int(lengths[end]),
                           acceptance_precision=float(chosen[end] / lengths[end]),
                           anchor_coverage=float(len(np.unique(pairs[distance <= threshold, 0])) / len(rows)))


def trusted_neighbors(count, pairs, distance, threshold):
    depth = np.zeros(count, dtype=np.int64)
    index = np.arange(count)[:, None].repeat(MAX_NEIGHBORS, axis=1)
    trust = np.zeros(index.shape, dtype=np.float32)
    order = np.lexsort((pairs[:, 1], distance, pairs[:, 0]))
    for where in order[distance[order] <= threshold]:
        anchor, source = pairs[where]
        slot = depth[anchor]
        if slot < MAX_NEIGHBORS:
            index[anchor, slot] = source
            trust[anchor, slot] = .68 + .32 * np.clip((threshold - distance[where]) / .30, 0., 1.)
            depth[anchor] += 1
    return index, trust


@torch.inference_mode()
def part_quality(rgb, depth, bank, device, donors=None):
    sites, valid = v3._neighbors(device)
    xyz = depth["fused_xyz"]
    names = ("plane", "real", "donor", "permuted") if donors is not None else ("plane", "real")
    result = {name: torch.empty_like(bank["confidence"]) for name in names}
    generator = torch.Generator(device="cpu").manual_seed(v3.PERMUTATION_SEED)
    flat_error = 0.
    for start in range(0, len(xyz), v3.CHUNK):
        sl = slice(start, start + v3.CHUNK)
        mask = v3._merge_parts(rgb["masks"][sl].to(device=device, dtype=torch.float32), torch.add).clamp(0, 1)
        quality = depth["reliability"][sl].to(device=device, dtype=torch.float32).clamp(0, 1)
        check = (mask * quality[:, None]).sum(2) / mask.sum(2).clamp_min(EPS)
        appearance = bank["confidence"][sl] * (.60 + .40 * check)
        weight = (mask[..., None] * mask[:, :, sites]).sqrt() * valid
        support = weight.sum((2, 3))
        total = support.clamp_min(EPS)
        points = xyz[sl].to(device)
        z = points[..., 2]
        values = {"real": z}
        if donors is not None:
            values["donor"] = xyz[donors[sl], :, 2].to(device)
            permutation = torch.rand(z.shape, generator=generator).argsort(1).to(device)
            values["permuted"] = z.gather(1, permutation)
        if start == 0:
            projection = points / points[..., 2:3]
            values["flat_audit"] = projection[..., 2]
        planar = appearance * (.32 + .68 * (support / total).clamp(0, 1))
        result["plane"][sl] = planar
        for name, field in values.items():
            edges = v3._depth_gate(field, quality, sites)
            surviving = (weight * edges[:, None]).sum((2, 3)) / total
            # A part with no semantic edges cannot supply a donor.
            confidence = appearance * (.32 + .68 * surviving.clamp(0, 1))
            if name == "flat_audit":
                flat_error = float((confidence - planar).abs().max().cpu())
            else:
                result[name][sl] = confidence
    if flat_error > 1e-6:
        raise ValueError("The physical unit-depth projection must reproduce the planar visibility")
    return result, flat_error


def _part_plan(quality, neighbors, links):
    source_quality = quality[neighbors]
    difference = source_quality - quality[:, None, :]
    allowed = (quality[:, None, :] < .57) & (source_quality >= .43) & (difference >= .14) & (links[..., None] > 0)
    score = torch.where(allowed, difference * links[..., None], -1.)
    best, choice = score.max(dim=1)
    provider = neighbors.gather(1, choice)
    frame = torch.arange(len(quality), device=quality.device)[:, None]
    provider = torch.where(best > 0, provider, frame)
    weight = (.21 + 1.40 * best).clamp(.25, .91)
    weight = torch.where((quality < .17) & (best > 0), weight.clamp_min(.84), weight)
    weight = torch.where(best > 0, weight, 0.)
    return provider, weight


@torch.inference_mode()
def build_views(bank, native, reliability, neighbors, link_trust, device):
    candidates = torch.as_tensor(neighbors, device=device)
    links = torch.as_tensor(link_trust, device=device)
    families = torch.as_tensor(NATIVE_FAMILIES, device=device)
    group = torch.arange(len(v3.PARTS), device=device)[None]
    part_ids = torch.arange(len(NATIVE_FAMILIES), device=device)[None]
    completed = {}
    plans = {}
    for name, confidence in reliability.items():
        provider, mix = _part_plan(confidence, candidates, links)
        tokens = bank[name].float()
        alternate = tokens[provider, group]
        proto = torch.where(mix[..., None] > 0,
                            F.normalize(tokens * (1 - mix[..., None]) + alternate * mix[..., None], dim=-1), tokens)
        old_conf = bank["confidence"]
        filled_conf = torch.maximum(old_conf, mix * old_conf[provider, group] + (1 - mix) * old_conf)
        source = provider[:, families]
        support = native["visibility"][source, part_ids]
        balance = mix[:, families] * support
        original = native["parts"]
        changed = original * (1 - balance[..., None]) + original[source, part_ids] * balance[..., None]
        parts = torch.where(balance[..., None] > 0, F.normalize(changed, dim=-1), original)
        visible = torch.maximum(native["visibility"], balance)
        completed[name] = dict(prototype=proto.half(), confidence=filled_conf, parts=parts.half(), visibility=visible,
                               native_active=(balance > 0).any(1))
        plans[name] = dict(provider=provider.cpu().numpy(), weight=mix.cpu().numpy())
    return completed, plans


def _prototype_distance(prototype, confidence, a, b, native):
    distance = (prototype[a].float() - prototype[b].float()).norm(dim=-1)
    weight = confidence[a] * confidence[b]
    mass = weight.sum(1)
    values = (distance * weight).sum(1)
    mean = (values + .45 * native) / (mass + .45)
    best = distance.masked_fill(weight < .10, 3.).amin(1)
    best = torch.where(best < 3., best, native)
    return mean, best, mass


@torch.inference_mode()
def pair_deltas(bank, native, completed, pairs, device):
    features = {name: np.empty((len(pairs), len(FEATURE_NAMES)), dtype=np.float32) for name in completed}
    for start in range(0, len(pairs), 1024):
        sl = slice(start, start + 1024)
        a, b = torch.as_tensor(pairs[sl], device=device).unbind(1)
        same, local, _, count = _native_distance(native, a, b, native["parts"], native["visibility"])
        for name, value in completed.items():
            pre, best_pre, common = _prototype_distance(bank[name], bank["confidence"], a, b, same)
            post, best_post, final = _prototype_distance(value["prototype"], value["confidence"], a, b, same)
            dist, part, _, active = _native_distance(native, a, b, value["parts"], value["visibility"])
            native_active = value["native_active"][a] | value["native_active"][b]
            zero = torch.zeros_like(dist)
            values = torch.stack((torch.where(native_active, dist - same, zero), torch.where(native_active, part - local, zero),
                                  post - pre, best_post - best_pre, active - count, final - common), dim=1)
            features[name][sl] = values.cpu().numpy()
    if not all(np.isfinite(value).all() for value in features.values()):
        raise ValueError("Nonfinite completed part distance")
    return features


def audit_plans(plans, neighbors, trust, flat_error, nq):
    real, plane = plans["real"], plans["plane"]
    actual = real["weight"] > 0
    influence = (real["provider"] != plane["provider"]) | (np.abs(real["weight"] - plane["weight"]) > .005)
    if not np.any(actual) or not np.any(influence):
        raise ValueError("Real depth must activate completion and change actions relative to the planar control")
    values = dict(trusted_anchors=int(np.any(trust > 0, axis=1).sum()), trusted_links=int(np.sum(trust > 0)),
                  true_completed_parts=int(actual.sum()), true_completed_crops=int(np.any(actual, axis=1).sum()),
                  true_query_completed_parts=int(actual[:nq].sum()), geometry_changed_parts=int(influence.sum()),
                  geometry_changed_query_parts=int(influence[:nq].sum()),
                  geometry_changed_source_or_activation_parts=int((real["provider"] != plane["provider"]).sum()),
                  physical_flat_visibility_max_abs=flat_error)
    values["completed_parts_by_condition"] = {name: int((data["weight"] > 0).sum()) for name, data in plans.items()}
    values["real_vs_control_changed_parts"] = {
        name: int(((real["provider"] != data["provider"]) | (np.abs(real["weight"] - data["weight"]) > .005)).sum())
        for name, data in plans.items() if name != "real"
    }
    for name, data in plans.items():
        valid = data["weight"] > 0
        belongs = np.any((data["provider"][:, :, None] == neighbors[:, None, :]) & (trust[:, None, :] > 0), axis=2)
        if np.any(valid & ~belongs):
            raise ValueError(f"Untrusted donor supplied a completed part ({name})")
    return values
