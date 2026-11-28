"""Select and replay paired Depth Anything V2 scorers under the frozen ranking protocol."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from . import offset_rank, ranking, stable_run
from . import surface_upgrade_features as features
from . import surface_upgrade_rank as scorer
from .bootstrap import ROOT
from .depth_anything import SOURCE, VIEW_CHECK
from .prepare import make_features, read_cache
from .protocol import DATASETS, evaluation_indices, phase_rows
from .scoring import camera_derangement, training_pairs
from .storage import read_json, save_json, save_tensors, sha256


STAGES = stable_run.STAGES
CONTROL_NAMES = ("original_aligned", "time", "fit_plane", "projected_plane", "shuffled")
RANK_TOLERANCE = .005
OFFICIAL_REFERENCE = {
    "occluded-duke": {
        "rank1_correct": {"raw": 1898, "reranked": 1936},
        "candidate_sha256": "31a7ae7d88d8d9a8ebd6efe5f596a067faf045d2bcc6c901bffa1252511b77b3",
    },
    "market": {
        "rank1_correct": {"raw": 3297, "reranked": 3298},
        "candidate_sha256": "227eec1c91b4545a8228a4e44709d7ebd64c4eab8dc29771291b956bf87efbd1",
    },
}
SETTINGS = {
    "version": 1,
    "reference": stable_run.SETTINGS,
    "appearance_features": list(features.APPEARANCE_NAMES),
    "geometry_features": list(features.GEOMETRY_NAMES),
    "joint_scorers": scorer.JOINT,
    "joint_weight_grid": [list(row) for row in scorer.JOINT_WEIGHTS],
    "no_offset_geometry_weights": list(scorer.LEGACY_WEIGHTS),
    "rank_tolerance": RANK_TOLERANCE,
}
SELECTION_COLUMNS = ("rank_guard", "selected_stage_rank1_delta", "worst_fold_rank1_delta",
                     "real_vs_controls_worst_fold_map_delta", "worst_fold_map_delta",
                     "other_stage_rank1_delta", "negative_total_weight")


def _tensor_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _extract(args, rows, index, device, task, digest):
    weights, cache, batch = ((args.rgb_weights, args.rgb_cache, args.rgb_batch) if task == "rgb" else
                             (args.depth_weights, args.surface_cache, args.depth_batch))
    if cache:
        payload = read_cache(cache, index, task, digest)
    else:
        payload = make_features(task, rows, index, weights, device, batch, args.workers, mirror=task == "surface")
    if task == "surface" and (payload.get("view_check") != VIEW_CHECK or payload.get("geometry_source") != SOURCE):
        raise ValueError("The upgrade requires the registered original/reflected depth features")
    return payload


def _check_recipe(recipe, dataset, data_root, original):
    _, dev = phase_rows(dataset, data_root, "development")
    if (recipe["settings"] != SETTINGS or recipe["dataset"] != dataset or
        recipe["development_signature"] != dev["split_signature"] or
        recipe["development_data_sha256"] != dev["data_sha256"] or
        recipe["original_recipe"] != original or recipe["selected_stage"] not in STAGES or
        not recipe["candidates"] or any(name not in scorer.VARIANTS for name in recipe["candidates"]) or
        recipe["variant"] not in recipe["candidates"] or recipe["iterations"] < 1):
        raise ValueError("Recipe differs from the registered train-only experiment")
    weights = (recipe["plane_weight"], recipe["geometry_weight"])
    if weights not in scorer.grid(recipe["variant"], original):
        raise ValueError("Recipe weights differ from the registered calibration grid")


def _fit(args, rows, rgb, depth, device, original, variants, iterations):
    prior = original["camera_penalty"].numpy()
    native = ranking.appearance_distance(rgb, device)
    timed = ranking.add_time(native, rows, args.dataset, prior)
    del native
    pairs, labels, weights = training_pairs(rows, timed)
    distances = timed[pairs[:, 0], pairs[:, 1]]
    del timed
    evidence = features.measure(rgb, depth, pairs, device, joint=any(name in scorer.JOINT for name in variants))
    print(f"Fitting {', '.join(variants)} on {len(pairs):,} pairs from {len({row.pid for row in rows})} identities", flush=True)
    models = {}
    for name in variants:
        models[name] = scorer.fit(name, evidence, labels, weights, distances, iterations,
                                  original_variant=original["recipe"]["variant"])
        print(f"Fitted {name}", flush=True)
    return models, len(pairs), hashlib.sha256(pairs.tobytes()).hexdigest()


def _assess(arm, correction, items, nq):
    return stable_run._assess(arm, correction, items, nq)


def _pair_delta(value, reference, mask, metric):
    delta = value["values"][:, metric] - reference["values"][:, metric]
    return float(np.nanmean(delta[mask]))


def _calibration_score(real, plane, wrong, original, calibration, folds, total_weight):
    ranks = {stage: _pair_delta(real[stage], original[stage], calibration, 0) for stage in STAGES}
    worst_rank = {stage: min(_pair_delta(real[stage], original[stage], fold, 0) for fold in folds)
                  for stage in STAGES}
    selected = max(STAGES, key=lambda stage: (ranks[stage], worst_rank[stage]))
    specificity = min(_pair_delta(real[selected], control[selected], fold, 1)
                      for control in (plane, wrong) for fold in folds)
    weakest_map = min(_pair_delta(real[stage], original[stage], fold, 1) for stage in STAGES for fold in folds)
    other_stage = STAGES[1 - STAGES.index(selected)]
    return selected, [int(min(ranks.values()) >= -RANK_TOLERANCE), ranks[selected], worst_rank[selected],
                      specificity, weakest_map, ranks[other_stage], -total_weight]


def _summaries(outcome, masks):
    result = {}
    for split, mask in masks.items():
        result[split] = {}
        for stage, values in outcome.items():
            metrics = ranking.summarize(values, mask)
            metrics["rank1_correct"] = int(np.nansum(values["values"][mask, 0]))
            result[split][stage] = metrics
    return result


def _query_subset(arm, items, mask):
    nq, ng = arm["raw"].shape
    qi, gi = np.unravel_index(arm["selected"], arm["raw"].shape)
    edges = mask[qi]
    local_row = np.cumsum(mask) - 1
    subset = {stage: arm[stage][mask] for stage in STAGES}
    subset.update(selected=local_row[qi[edges]] * ng + gi[edges],
                  peak=arm["peak"][mask], projection=arm["projection"][edges])
    return subset, [items[i] for i in np.flatnonzero(mask)] + items[nq:]


def _calibrate(args, arm, actual, donor, models, original, original_correction, items, index, variants, iterations):
    identities = np.asarray(index["masks"]["calibration"], dtype=bool)
    arm, items = _query_subset(arm, items, identities)
    nq = int(identities.sum())
    calibration = np.ones(nq, dtype=bool)
    folds = stable_run.calibration_masks(items, calibration)
    baseline = _assess(arm, original_correction, items, nq)
    masks = {"calibration": calibration, "fold_1": folds[0], "fold_2": folds[1]}
    trials = []
    for name in variants:
        model = models[name]
        real = scorer.predict(name, actual, model, original)
        wrong = scorer.wrong_geometry(name, donor, model, original)
        for plane_weight, geometry_weight in scorer.grid(name, original["recipe"]):
            planar = plane_weight * real.appearance
            projected = _assess(arm, planar, items, nq)
            aligned = _assess(arm, planar + geometry_weight * real.geometry, items, nq)
            shuffled = _assess(arm, planar + geometry_weight * wrong, items, nq)
            stage, score = _calibration_score(aligned, projected, shuffled, baseline, calibration, folds,
                                              plane_weight + geometry_weight)
            trial = dict(variant=name, selected_stage=stage, plane_weight=plane_weight,
                         geometry_weight=geometry_weight, score=score,
                         aligned=_summaries(aligned, masks), projected_plane=_summaries(projected, masks),
                         shuffled=_summaries(shuffled, masks))
            trials.append(trial)
            print(f"Calibration {name}, plane={plane_weight}, geometry={geometry_weight}: {score}", flush=True)
    chosen = max(trials, key=lambda trial: trial["score"])
    recipe = {key: chosen[key] for key in ("variant", "selected_stage", "plane_weight", "geometry_weight")}
    recipe.update(dataset=args.dataset, settings=SETTINGS, original_recipe=original["recipe"],
                  iterations=iterations, candidates=list(variants), selection_columns=list(SELECTION_COLUMNS),
                  development_signature=index["split_signature"], development_data_sha256=index["data_sha256"])
    return recipe, trials


def _frozen_comparison(arm, actual, donor, model, original, recipe, items, nq):
    name = recipe["variant"]
    real = scorer.predict(name, actual, model, original)
    plane = scorer.predict(name, actual, model, original, projected=True)
    wrong = scorer.wrong_geometry(name, donor, model, original)
    if (np.any(plane.geometry) or not np.array_equal(real.appearance, plane.appearance) or
        not np.any(real.geometry) or not np.any(real.geometry != wrong)):
        raise ValueError("Invalid paired geometry intervention")
    appearance = recipe["plane_weight"]
    geometry = recipe["geometry_weight"]
    base = appearance * real.appearance
    aligned = geometry * real.geometry
    shuffled = geometry * wrong
    corrections = {"fit_plane": appearance * real.fit_plane, "projected_plane": appearance * plane.appearance,
                   "shuffled": base + shuffled, "aligned": base + aligned}
    outcomes = {name: _assess(arm, delta, items, nq) for name, delta in corrections.items()}
    selected = arm["projection"]
    change = aligned[selected] - shuffled[selected]
    diagnostics = dict(actual_nonzero_fraction=float(np.mean(aligned[selected] != 0)),
                       flat_max_abs=float(np.abs(plane.geometry[selected]).max()),
                       effective_abs_correction_quantiles=np.percentile(np.abs(aligned[selected]), (10, 50, 90)).tolist(),
                       aligned_donor_difference_quantiles=np.percentile(change, (10, 50, 90)).tolist(),
                       aligned_donor_distinct_fraction=float(np.mean(change != 0)))
    if actual.quality is not None:
        diagnostics["paired_reliability_quantiles"] = np.percentile(actual.quality[selected], (10, 50, 90)).tolist()
    return outcomes, diagnostics


def _targets(dataset, summary):
    aligned = summary["aligned"]["official"]
    original = summary["original_aligned"]["official"]
    status = {}
    thresholds = {}
    for stage in STAGES:
        new, old = aligned[stage], original[stage]
        nq = new["valid_queries"]
        if nq != old["valid_queries"]:
            raise ValueError("Upgrade and original must use the same valid queries")
        if dataset == "market":
            needed = (976 * nq + 999) // 1000
            target = .976
        else:
            published = OFFICIAL_REFERENCE[dataset]["rank1_correct"][stage]
            needed = published + (nq + 99) // 100
            target = published / nq + .01
        status[stage] = new["rank1_correct"] >= needed
        thresholds[stage] = dict(rank1=target, minimum_correct_queries=needed,
                                 original_correct_queries=old["rank1_correct"], correct_queries=new["rank1_correct"],
                                 net_queries=new["rank1_correct"] - old["rank1_correct"], valid_queries=nq)
    status["either"] = any(status[stage] for stage in STAGES)
    status["both"] = all(status[stage] for stage in STAGES)
    return status, thresholds


def _report(args, index, items, pairs, outcomes, model, diagnostics, depth, start, original_digest):
    nq = index["query"]
    masks = {key: np.asarray(value, dtype=bool) for key, value in index["masks"].items()}
    summaries = {name: _summaries(value, masks) for name, value in outcomes.items()}
    for name, summary in summaries.items():
        for split, stages in summary.items():
            metrics = " | ".join(f"{stage} {100*v['rank1']:.3f}/{100*v['mAP']:.3f}" for stage, v in stages.items())
            print(f"{name} {split}: {metrics}", flush=True)
    report_split = "official" if args.phase == "official" else "confirmation"
    mask = masks[report_split]
    intervals = {name: {stage: ranking.identity_bootstrap(outcomes["aligned"][stage], outcomes[name][stage],
                                                         items[:nq], mask) for stage in STAGES}
                 for name in CONTROL_NAMES}
    comparisons = {}
    for name in CONTROL_NAMES:
        comparisons[name] = {}
        for stage in STAGES:
            new, old = outcomes["aligned"][stage], outcomes[name][stage]
            new_rank, old_rank = new["values"][mask, 0], old["values"][mask, 0]
            comparisons[name][stage] = dict(rank1_delta=_pair_delta(new, old, mask, 0),
                                            mAP_delta=_pair_delta(new, old, mask, 1),
                                            recovered=int(np.sum((new_rank == 1) & (old_rank == 0))),
                                            regressed=int(np.sum((new_rank == 0) & (old_rank == 1))))
    report = dict(dataset=args.dataset, phase=args.phase, recipe=model["recipe"], stages=summaries,
                  source_index={key: v for key, v in index.items() if key != "masks"},
                  paired_intervals=intervals, paired_comparisons=comparisons, comparison_split=report_split,
                  query_count=nq, gallery_count=len(items) - nq, candidate_count=len(pairs),
                  candidate_sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),
                  fit_pair_count=model["fit_pair_count"], fit_pair_sha256=model["fit_pair_sha256"],
                  original_model_sha256=original_digest, weights_sha256=model["context"]["weights_sha256"],
                  geometry_seconds=depth["seconds"], geometry_peak_gpu_bytes=depth["peak_gpu_bytes"],
                  total_seconds=time.monotonic() - start, **diagnostics)
    if args.phase == "development":
        report["calibration_trials"] = model["trials"]
    else:
        report["target_status"], report["target_rank1"] = _targets(args.dataset, summaries)
        expected = OFFICIAL_REFERENCE[args.dataset]
        remeasured = {stage: summaries["original_aligned"]["official"][stage]["rank1_correct"] for stage in STAGES}
        report["official_reference_checks"] = dict(expected=expected, measured_rank1_correct=remeasured,
               paired_rank1_matches_archive=remeasured == expected["rank1_correct"],
               candidate_hash_matches_archive=report["candidate_sha256"] == expected["candidate_sha256"])
    saved = {"query_names": [Path(row.path).name for row in items[:nq]],
             "query_identities": torch.tensor([row.pid for row in items[:nq]]),
             "masks": {key: torch.from_numpy(value) for key, value in masks.items()}}
    for label, attribute in (("outcomes", "values"), ("first_positive_ranks", "first_positive_rank"), ("top_rows", "top")):
        saved[label] = {name: {stage: torch.from_numpy(v[attribute]) for stage, v in outcome.items()}
                        for name, outcome in outcomes.items()}
    save_tensors(saved, args.output / "per_query.pt", 8_000_000)
    save_json(report, args.output / "results.json")


def run(args):
    start = time.monotonic()
    device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "model.pt"
    fitting_path = args.output / "fitting.pt"
    recipe_path = args.output / "recipe.json"
    if not args.resume and any(p.exists() for p in (target, fitting_path, recipe_path, args.output / "results.json")):
        raise FileExistsError("Use a free output path or --resume")
    source = args.model or (target if args.resume and target.is_file() else None)
    restored = _tensor_state(source) if source else None
    recipe = read_json(args.recipe) if args.recipe else None
    if restored is not None:
        if recipe is not None and recipe != restored["recipe"]:
            raise ValueError("The checkpoint uses a different frozen recipe")
        recipe = restored["recipe"]
    elif args.resume and recipe_path.is_file():
        recipe = read_json(recipe_path)
    if args.phase == "official" and recipe is None:
        raise ValueError("Official evaluation needs a training-only development recipe")

    original_path = args.baseline_model or (ROOT / "weights" / "pairs" /
                     f"{args.dataset}{'_development' if args.phase == 'development' else ''}.pt")
    original = _tensor_state(original_path)
    original_digest = sha256(original_path)
    if original["recipe"]["settings"] != stable_run.SETTINGS:
        raise ValueError("Use the original registered surface baseline heads")
    if recipe is not None:
        _check_recipe(recipe, args.dataset, args.data_root, original["recipe"])
        if args.iterations is not None and args.iterations != recipe["iterations"]:
            raise ValueError("The iteration limit is locked by the development recipe")
    iterations = recipe["iterations"] if recipe is not None else (args.iterations or 16)
    variants = tuple(recipe["candidates"]) if recipe is not None else tuple(dict.fromkeys(args.candidates or scorer.VARIANTS))
    if recipe is not None and args.candidates and tuple(args.candidates) != variants:
        raise ValueError("The candidates are locked by the development recipe")
    fit_variants = (recipe["variant"],) if args.phase == "official" else variants
    rows, index = phase_rows(args.dataset, args.data_root, args.phase)
    digests = dict(rgb=sha256(args.rgb_weights), surface=sha256(args.depth_weights))
    if original["index"] != index or original["weights_sha256"] != digests:
        raise ValueError("Original baseline, crop order, or frozen appearance and depth assets differ")
    context = dict(index=index, weights_sha256=digests, original_model_sha256=original_digest,
                   variants=list(fit_variants), settings=SETTINGS, iterations=iterations)
    state = restored
    if state is None and args.resume and fitting_path.is_file():
        state = _tensor_state(fitting_path)
    if state is not None and state["context"] != context:
        raise ValueError("The checkpoint uses a different phase, image order, assets, or candidates")
    if args.phase == "official":
        if recipe_path.is_file() and read_json(recipe_path) != recipe:
            raise ValueError("Output directory contains a different frozen recipe")
        save_json(recipe, recipe_path)

    rgb = _extract(args, rows, index, device, "rgb", digests["rgb"])
    depth = _extract(args, rows, index, device, "surface", digests["surface"])
    if state is None:
        fit = slice(index["fit"])
        models, pair_count, pair_digest = _fit(args, rows[fit], stable_run._subset(rgb["features"], fit),
                                               stable_run._subset(depth["features"], fit), device, original,
                                               fit_variants, iterations)
        state = dict(context=context, heads=models, fit_pair_count=pair_count, fit_pair_sha256=pair_digest)
        save_tensors(state, fitting_path, 1_000_000)

    if recipe is not None and restored is None and args.phase == "official":
        state.update(recipe=recipe, trials=[])
        save_tensors(state, target, 1_000_000)
    eval_ids = evaluation_indices(index)
    items = [rows[i] for i in eval_ids]
    image_features = stable_run._subset(rgb["features"], eval_ids)
    surfaces = stable_run._subset(depth["features"], eval_ids)
    nq = index["query"]
    native = ranking.appearance_distance(image_features, device)
    arms, pairs = ranking.make_graph_inputs(native, items, args.dataset, original["camera_penalty"].numpy(), nq)
    del native
    needs_joint = any(name in scorer.JOINT for name in (fit_variants if recipe is None else (recipe["variant"],)))
    actual = features.measure(image_features, surfaces, pairs, device, joint=needs_joint)
    cameras = np.array([row.cam for row in items])
    permutation = camera_derangement(cameras)
    donor = features.measure(image_features, surfaces, pairs, device, joint=needs_joint,
                             appearance=False, donors=permutation)
    print(f"Measured paired evidence on {len(pairs):,} fixed candidate edges", flush=True)

    original_recipe = original["recipe"]
    original_variant = original_recipe["variant"]
    original_plane = original_recipe["plane_weight"] * offset_rank.correction(actual.plane, original["plane_head"])
    original_3d = original_recipe["geometry_weight"] * offset_rank.correction(
        actual.gated[original_variant], original["geometry_heads"][original_variant])
    arm = arms["time"]
    if recipe is None or (args.phase == "development" and restored is None):
        calibrated, trials = _calibrate(args, arm, actual, donor, state["heads"], original,
                                        original_plane + original_3d, items, index, variants, iterations)
        if recipe is not None and calibrated != recipe:
            raise ValueError("Resumed training data produces a different previously selected recipe")
        recipe = calibrated
        state.update(recipe=recipe, trials=trials)
        save_json(recipe, recipe_path)
        save_tensors(state, target, 1_000_000)
        print(f"Locked {recipe['variant']} from original-training calibration for {recipe['selected_stage']}", flush=True)
    outcomes = {
        "image": stable_run._reference(arms["image"], items, nq),
        "time": stable_run._reference(arm, items, nq),
        "original_planar": _assess(arm, original_plane, items, nq),
        "original_aligned": _assess(arm, original_plane + original_3d, items, nq),
    }
    extra, diagnostics = _frozen_comparison(arm, actual, donor, state["heads"][recipe["variant"]],
                                            original, recipe, items, nq)
    diagnostics["physical_projection_audit"] = features.audit_projection(
        image_features, surfaces, pairs, actual.plane, device, joint=recipe["variant"] in scorer.JOINT)
    diagnostics["wrong_geometry_distinct_crop_fraction"] = float(np.mean(permutation != np.arange(len(items))))
    diagnostics["wrong_geometry_same_camera"] = bool(np.array_equal(cameras, cameras[permutation]))
    outcomes.update(extra)
    _report(args, index, items, pairs, outcomes, state, diagnostics, depth, start, original_digest)
    print(f"Wrote {args.output / 'results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--phase", choices=("development", "official"), required=True)
    for name in ("data-root", "rgb-weights", "depth-weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("recipe", "model", "baseline-model", "rgb-cache", "surface-cache"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--candidates", choices=scorer.VARIANTS, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--iterations", type=int)
    for name, default in (("workers", 4), ("threads", 4), ("rgb-batch", 32), ("depth-batch", 16)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if (args.workers < 0 or min(args.threads, args.rgb_batch, args.depth_batch) < 1 or
        (args.iterations is not None and args.iterations < 1) or (args.model and args.resume)):
        parser.error("Use valid workers, batches and iteration limits and one model loading mode")
    if args.phase == "development" and args.recipe:
        parser.error("Development selects a recipe or resumes/replays its own checkpoint")
    if args.phase == "official" and args.candidates:
        parser.error("Official evaluation uses the frozen development selection")
    if args.phase == "official" and not (args.recipe or args.model or args.resume):
        parser.error("Official evaluation needs the development recipe or a frozen checkpoint")
    run(args)


if __name__ == "__main__":
    main()
