"""Build RGB distances, use public camera/frame metadata, and evaluate fixed rankings."""
from pathlib import Path

import numpy as np
import torch

from .bootstrap import baseline_source
from .camera_prior import camera_time, signed_bins
from .reciprocal import standard_rows
from .scoring import RGB_KEYS


GRAPH = (20, 6, .3)
TIME_STRENGTH = .25
TIME_SMOOTHING = 1500
NEIGHBOR_BUDGET = (64, 32)


@torch.inference_mode()
def appearance_distance(features, device, chunk_size=192):
    baseline_source()
    from occreid.evaluation import retrieval_distance

    banks = {k: features[k] for k in RGB_KEYS}
    result = retrieval_distance(banks, banks, mode="parts", rule="bpbreid",
                                device=device, chunk_size=chunk_size)
    np.fill_diagonal(result, 0)
    return result


def reranked_rows(matrix, nq):
    k1, k2, blend = GRAPH
    return standard_rows(matrix, nq, min(k1, len(matrix) - 1), min(k2, len(matrix)), blend)[:, nq:]


def add_time(matrix, rows, dataset, penalty, strength=TIME_STRENGTH):
    cameras, frames = camera_time(rows, dataset)
    result = np.empty_like(matrix)
    for left in range(0, len(matrix), 192):
        sl = slice(left, left + 192)
        bins = signed_bins(frames[None, :] - frames[sl, None])
        result[sl] = matrix[sl] + strength * penalty[cameras[sl, None], cameras[None, :], bins]
    np.fill_diagonal(result, 0)
    return result


def candidate_indices(raw, rr, cameras):
    rows, cols = raw.shape
    lengths = (min(NEIGHBOR_BUDGET[0], cols), min(NEIGHBOR_BUDGET[1], cols))
    selected = []
    for i in range(rows):
        different_view = cameras[i] != cameras[rows:]
        a = np.argpartition(np.where(different_view, raw[i], np.inf), lengths[0] - 1)[:lengths[0]]
        b = np.argpartition(np.where(different_view, rr[i], np.inf), lengths[1] - 1)[:lengths[1]]
        kept = np.unique(np.r_[a, b])
        selected.append(i * cols + kept[different_view[kept]])
    return np.concatenate(selected)


def make_graph_inputs(native, rows, dataset, penalty, nq):
    """Keep the reciprocal graph fixed so every geometry control sees the same candidate graph."""
    cameras = np.array([r.cam for r in rows], dtype=np.int32)
    timed = add_time(native, rows, dataset, penalty)
    arms = {}
    for name, matrix in (("image", native), ("time", timed)):
        raw = matrix[:nq, nq:].copy()
        rr = reranked_rows(matrix, nq)
        kept = candidate_indices(raw, rr, cameras)
        arms[name] = dict(raw=raw, reranked=rr, selected=kept,
                          peak=matrix[:, :nq].max(0))
    codes = np.union1d(arms["image"]["selected"], arms["time"]["selected"])
    if not len(codes):
        raise ValueError("No cross-camera geometry candidates")
    _, ng = arms["image"]["raw"].shape
    pairs = np.column_stack((codes // ng, codes % ng + nq))
    for arm in arms.values():
        arm["projection"] = np.searchsorted(codes, arm["selected"])
    return arms, pairs


def blend_scores(arm, correction, alpha):
    raw, rr = arm["raw"].copy(), arm["reranked"].copy()
    qi, gi = np.unravel_index(arm["selected"], raw.shape)
    original = raw[qi, gi]
    corrected = np.maximum(original + alpha * correction[arm["projection"]], 0)
    raw[qi, gi] = corrected
    rr[qi, gi] += GRAPH[2] * (corrected - original) / arm["peak"][qi]
    return raw, rr


def assess(distance, rows, nq):
    """Protocol-equivalent per-query AP/CMC with evaluable queries marked."""
    ids = np.array([row.pid for row in rows])
    cameras = np.array([row.cam for row in rows])
    gallery_ids, gallery_cameras = ids[nq:], cameras[nq:]
    size = len(gallery_ids)
    values = np.full((nq, 4), np.nan)
    top = np.full(nq, -1, dtype=np.int32)
    rank = np.full(nq, -1, dtype=np.int32)
    positions = np.arange(1, size + 1, dtype=np.float64)
    for qi, scores in enumerate(distance):
        order = np.argsort(scores, kind="stable")
        keep = (gallery_ids[order] != -1) & ((gallery_ids[order] != ids[qi]) |
                                              (gallery_cameras[order] != cameras[qi]))
        ordered = order[keep]
        matches = gallery_ids[ordered] == ids[qi]
        correct = np.flatnonzero(matches)
        if not len(correct):
            continue
        first = correct[0]
        ap = ((np.arange(1, len(correct) + 1)) / positions[correct]).mean()
        values[qi] = first == 0, ap, first < 5, first < 10
        top[qi], rank[qi] = ordered[0] + nq, first + 1
    return dict(values=values, top=top, first_positive_rank=rank)


def summarize(outcome, mask):
    values = outcome["values"][mask]
    valid = values[np.isfinite(values[:, 0])]
    if not len(valid):
        raise ValueError("The requested identity partition has no valid query")
    return dict(zip(("rank1", "mAP", "rank5", "rank10"), valid.mean(0).tolist(), strict=True),
                valid_queries=len(valid), skipped_queries=len(values) - len(valid))


def identity_bootstrap(outcome, baseline, rows, mask):
    """Cluster by query identity to respect dependence among multiple camera views."""
    diff = (outcome["values"] - baseline["values"])[mask, :2]
    ids = np.array([r.pid for r, active in zip(rows, mask, strict=False) if active])
    good = np.isfinite(diff).all(1)
    _, inverse = np.unique(ids[good], return_inverse=True)
    sizes = np.bincount(inverse)
    if not len(sizes):
        raise ValueError("Cannot bootstrap an empty partition")
    buckets = np.array([np.bincount(inverse, weights=diff[good, i]) for i in range(2)]).T
    rng = np.random.default_rng(1799)
    choices = rng.integers(0, len(sizes), size=(3000, len(sizes)))
    means = buckets[choices].sum(1) / sizes[choices].sum(1)[:, None]
    interval = np.percentile(means, (2.5, 97.5), axis=0).T.tolist()
    return dict(rank1=interval[0], mAP=interval[1], identities=len(sizes), samples=len(choices))


def errors(outcome, baseline, rows):
    new, old = outcome["values"][:, 0], baseline["values"][:, 0]
    fixed = np.flatnonzero((old == 0) & (new == 1))
    lost = np.flatnonzero((old == 1) & (new == 0))

    def describe(selection):
        return [dict(query=Path(rows[i].path).name,
                     old_top=Path(rows[baseline["top"][i]].path).name,
                     new_top=Path(rows[outcome["top"][i]].path).name,
                     old_rank=int(baseline["first_positive_rank"][i]),
                     new_rank=int(outcome["first_positive_rank"][i])) for i in selection]

    return dict(recovered=len(fixed), regressed=len(lost), fixed_examples=describe(fixed),
                regressions=describe(lost))
