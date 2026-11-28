"""Evaluate the Market-1501 model on test-only benchmarks."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256 as hash_bytes
from types import SimpleNamespace

import numpy as np
import torch

from evaluation_inputs import get_rgb, init_evaluation
from run_surface_v4 import depth_cache


DATASETS = {
    "occluded-reid": ("Occluded_REID", "occluded_body_images", "tif", 200),
    "partial-reid": ("Partial_REID", "partial_body_images", "jpg", 60),
}


def official_samples(dataset, supplied_root):
    from reid3d.protocol import Sample

    name, probes, extension, identities = DATASETS[dataset]
    candidates = [supplied_root, supplied_root / name]
    if name == "Partial_REID":
        candidates.append(supplied_root / "Partial-REID_Dataset")
    root = next((path for path in candidates if (path / probes).is_dir()), None)
    if root is None:
        raise FileNotFoundError(f"{name} requires {probes} and whole_body_images")
    digest = hash_bytes()
    samples, populations = [], []
    for split in (probes, "whole_body_images"):
        paths = sorted((root / split).rglob(f"*.{extension}"))
        pids = [int(path.stem.split("_", 1)[0]) for path in paths]
        counts = Counter(pids)
        if len(pids) != 5 * identities or len(counts) != identities or set(counts.values()) != {5}:
            raise ValueError(f"Wrong official {name} split {split}: {len(paths)} images, {len(counts)} identities")
        for path, person in zip(paths, pids, strict=True):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hash_bytes(path.read_bytes()).digest())
            samples.append(Sample(str(path), person, -1, len(samples)))
        populations.append(set(pids))
    if populations[0] != populations[1]:
        raise ValueError("Every official query identity must be represented in the gallery")
    return samples, 5 * identities, digest.hexdigest()


class UntimedRanking:
    """Keep the native graph and allow every query/gallery pair to be scored."""

    def __init__(self, native, rows, nq):
        self.native = native
        self.native_assess = native.assess
        self.roles = np.r_[np.zeros(nq, dtype=np.int32), np.ones(len(rows) - nq, dtype=np.int32)]
        self.metric_rows = [replace(row, cam=int(role)) for row, role in zip(rows, self.roles, strict=True)]

    def __getattr__(self, name):
        return getattr(self.native, name)

    def make_graph_inputs(self, distances, rows, dataset, penalty, nq):
        raw = distances[:nq, nq:].copy()
        reranked = self.native.reranked_rows(distances, nq)
        choices = self.native.candidate_indices(raw, reranked, self.roles)
        if not len(choices):
            raise ValueError("The fixed query/gallery candidate graph is empty")
        query, gallery = np.divmod(choices, raw.shape[1])
        pairs = np.column_stack((query, gallery + nq))
        arm = dict(raw=raw, reranked=reranked, selected=choices, peak=distances[:, :nq].max(0),
                   projection=np.arange(len(choices)))
        return {"image": arm, "time": arm}, pairs

    def assess(self, distance, rows, nq):
        return self.native_assess(distance, self.metric_rows, nq)



@torch.inference_mode()
def run(args):
    from reid3d import ranking, surface_completion_upgrade, surface_pool_features
    from reid3d.scoring import camera_derangement
    from reid3d.storage import save_json, sha256

    rows, nq, files = official_samples(args.dataset, args.data)
    state_path = args.root / "results/market/model.pt"
    state = torch.load(state_path, weights_only=True, map_location="cpu")
    market = SimpleNamespace(**{**vars(args), "dataset": "market"})
    device, model, cfg, appearance = init_evaluation(market)
    if state["provenance"]["appearance_sha256"] != appearance["checkpoint_sha256"]:
        raise ValueError("Refit the Market-1501 calibration for the current appearance checkpoint")
    rgb = get_rgb(model, cfg, rows, device, with_tokens=True)
    depth = depth_cache(args, rows, "test", device)
    rank = UntimedRanking(ranking, rows, nq)
    arms, pairs = rank.make_graph_inputs(ranking.appearance_distance(rgb, device), rows, "market", None, nq)
    donors = camera_derangement(np.full(len(rows), -1, dtype=np.int32))
    bank, _ = surface_pool_features.build(rgb, depth, device, donors=donors)
    correction, _, _ = surface_completion_upgrade._reference(
        rgb, depth, pairs, bank, donors, state["original"], state["reference"], device)
    raw, reranked = ranking.blend_scores(arms["time"], correction["aligned"], 1.)
    result = dict(dataset=args.dataset, training_dataset="market", query_count=nq,
                  gallery_count=len(rows) - nq, sample_files_sha256=files,
                  geometry_state_sha256=sha256(state_path))
    for stage, matrix in (("raw", raw), ("reranked", reranked)):
        metrics = rank.summarize(rank.assess(matrix, rows, nq), np.ones(nq, dtype=bool))
        if metrics["valid_queries"] != nq:
            raise ValueError("An official query was dropped")
        result[stage] = metrics
    save_json(result, args.output / "results.json")
    for stage in ("raw", "reranked"):
        values = result[stage]
        print(f"{stage}: Rank-1 {100 * values['rank1']:.2f}%, mAP {100 * values['mAP']:.2f}%")
