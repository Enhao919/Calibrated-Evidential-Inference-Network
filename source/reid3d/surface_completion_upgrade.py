"""Calibrate V3 part completion on original training identities only."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import ranking, stable_run
from . import surface_completion_features as completion
from . import surface_completion_rank as scorer
from . import surface_local_upgrade as shared
from . import surface_pool_features as pooling
from . import surface_pool_rank as v3_rank
from . import surface_pool_upgrade as v3
from . import surface_upgrade as original_run
from .bootstrap import ROOT
from .protocol import DATASETS, evaluation_indices, phase_rows
from .scoring import camera_derangement, training_pairs
from .storage import read_json, save_json, save_tensors, sha256


STAGES = shared.STAGES
SETTINGS = dict(version=1, reference=v3.SETTINGS, max_steps=completion.MAX_STEPS, max_neighbors=completion.MAX_NEIGHBORS,
                link_precision=completion.MIN_LINK_PRECISION, features=list(completion.FEATURE_NAMES),
                variant_grids={key: list(value) for key, value in scorer.GRIDS.items()})
SPECIFIC = ("plane_completion", "donor_completion", "permuted_completion")
CONTROLS = ("no_completion", "fit_plane", "projected_pool", "shuffled", "depth_permuted", *SPECIFIC)
SELECTION = ("rank_and_map_guard", "rank1_gain", "weakest_fold_rank1_gain", "depth_completion_support",
             "depth_completion_map_gain", "weakest_fold_map_gain", "negative_strength")


def _geometry(rows, rgb, depth, bank, native, dataset, step, start, threshold, device, donors=None):
    links, gaps = completion.temporal_pairs(rows, dataset, step, start)
    distance = completion.link_distances(native, links, gaps, device)
    link_audit = {}
    if threshold is None:
        threshold, link_audit = completion.fit_links(rows, distance, links)
    nearest, trust = completion.trusted_neighbors(len(rows), links, distance, threshold)
    qualities, flat_error = completion.part_quality(rgb, depth, bank, device, donors)
    finished, plans = completion.build_views(bank, native, qualities, nearest, trust, device)
    audit = completion.audit_plans(plans, nearest, trust, flat_error, start)
    return finished, plans, audit, threshold, link_audit


def _fit(args, rows, rgb, depth, original, device, iterations, locked_cadence):
    step, gaps = completion.cadence(rows, args.dataset)
    if locked_cadence is not None and step != locked_cadence:
        raise ValueError("The original training cadence differs from the frozen development recipe")
    distance = ranking.appearance_distance(rgb, device)
    timed = ranking.add_time(distance, rows, args.dataset, original["camera_penalty"].numpy())
    del distance
    pairs, labels, weights = training_pairs(rows, timed)
    offsets = timed[pairs[:, 0], pairs[:, 1]]
    del timed
    native = completion._native(rgb, device)
    bank, capacity = pooling.build(rgb, depth, device)
    finished, _, audit, threshold, link_audit = _geometry(rows, rgb, depth, bank, native, args.dataset, step, 0, None, device)
    evidence = completion.pair_deltas(bank, native, finished, pairs, device)
    print(f"Fitting completion on {len(pairs):,} original-training pairs, cadence {step}, link threshold {threshold:.4f}", flush=True)
    return dict(heads=scorer.fit(evidence, labels, weights, offsets, iterations), cadence=step, link_threshold=threshold,
                fit_pair_count=len(pairs), fit_pair_sha256=shared._digest(pairs), fit_link_audit=link_audit,
                fit_completion_audit=audit, fit_capacity_max_abs=capacity,
                fitting_cadence_counts=[[gap, count] for gap, count in gaps.items()])


def _reference(rgb, depth, pairs, bank, donors, original, frozen, device):
    measured = pooling.pairs(bank, pairs)
    plane, real = v3._shape(rgb, depth, pairs, device)
    _, wrong = v3._shape(rgb, depth, pairs, device, donors=donors)
    key = original["recipe"]["variant"]
    old_plane, old_aligned = v3._original(plane, real[key], original)
    recipe = frozen["recipe"]
    values = v3_rank.predict(recipe["variant"], frozen["heads"], measured, real[key], wrong[key])
    return v3_rank.blend(values, recipe["weights"]), old_plane, old_aligned


def _check_recipe(args, recipe, frozen, digest):
    _, development = phase_rows(args.dataset, args.data_root, "development")
    if (recipe["dataset"] != args.dataset or recipe["settings"] != SETTINGS or recipe["reference_recipe"] != frozen["recipe"] or
        recipe["development_signature"] != development["split_signature"] or recipe["development_data_sha256"] != development["data_sha256"] or
        recipe["variant"] not in recipe["candidates"] or any(name not in scorer.GRIDS for name in recipe["candidates"]) or
        recipe["weight"] not in scorer.GRIDS[recipe["variant"]] or recipe["selected_stage"] not in STAGES or
        recipe["iterations"] < 1 or not 1 <= recipe["cadence"] <= 600 or
        (args.phase == "development" and recipe["reference_development_sha256"] != digest)):
        raise ValueError("Frozen completion recipe is inconsistent with the original training phase or V3 checkpoint")


def _calibrate(args, index, arm, items, evidence, state, reference, frozen, context):
    mask = np.asarray(index["masks"]["calibration"], dtype=bool)
    arm, items = original_run._query_subset(arm, items, mask)
    nq = int(mask.sum())
    selection = np.ones(nq, dtype=bool)
    folds = stable_run.calibration_masks(items, selection)
    masks = dict(calibration=selection, fold_1=folds[0], fold_2=folds[1])
    baseline = stable_run._assess(arm, reference["aligned"], items, nq)
    delta = original_run._pair_delta
    trials = []
    for name in context["candidates"]:
        measured = scorer.predict(name, evidence, state["heads"])
        for weight in scorer.GRIDS[name]:
            scores = scorer.blend(reference, measured, weight)
            outcomes = shared._evaluate(arm, items, nq, scores, ("aligned", *SPECIFIC))
            aligned = outcomes["aligned"]
            ranks = {stage: delta(aligned[stage], baseline[stage], selection, 0) for stage in STAGES}
            maps = [delta(aligned[stage], baseline[stage], selection, 1) for stage in STAGES]
            guard = int(min(ranks.values()) >= -.005 and min(maps) >= -.003)
            stage_scores = {}
            for stage in STAGES:
                geom_rank = min(delta(aligned[stage], outcomes[case][stage], selection, 0) for case in SPECIFIC)
                geom_map = min(delta(aligned[stage], outcomes[case][stage], selection, 1) for case in SPECIFIC)
                fold_rank = min(delta(aligned[stage], baseline[stage], fold, 0) for fold in folds)
                fold_map = min(delta(aligned[stage], baseline[stage], fold, 1) for fold in folds)
                stage_scores[stage] = [guard, ranks[stage], fold_rank, int(geom_rank >= 0 and geom_map > 0), geom_map, fold_map, -weight]
            selected = max(stage_scores, key=stage_scores.get)
            trial = dict(variant=name, weight=weight, selected_stage=selected, score=stage_scores[selected], stage_scores=stage_scores,
                         metrics={case: original_run._summaries(value, masks) for case, value in outcomes.items()})
            trials.append(trial)
            print(f"Calibration {name}, weight {weight}, {selected}: {trial['score']}", flush=True)
    pick = max(trials, key=lambda value: value["score"])
    recipe = {key: pick[key] for key in ("variant", "weight", "selected_stage")}
    recipe.update(settings=SETTINGS, dataset=args.dataset, cadence=state["cadence"], reference_recipe=frozen["recipe"],
                  reference_development_sha256=context["reference_model_sha256"], candidates=context["candidates"],
                  iterations=context["iterations"], development_signature=index["split_signature"],
                  development_data_sha256=index["data_sha256"], selection_columns=list(SELECTION))
    return recipe, trials


def _report(args, items, index, outcomes, state, audit, plans, pairs, started):
    nq = index["query"]
    groups = {key: np.asarray(mask, dtype=bool) for key, mask in index["masks"].items()}
    summaries = {name: original_run._summaries(value, groups) for name, value in outcomes.items()}
    for name, value in summaries.items():
        for partition, stage in value.items():
            print(f"{name} {partition}: " + " | ".join(f"{k} {100*v['rank1']:.3f}/{100*v['mAP']:.3f}" for k, v in stage.items()), flush=True)
    split = "confirmation" if args.phase == "development" else "official"
    mask = groups[split]
    paired, intervals = {}, {}
    for name in CONTROLS:
        paired[name], intervals[name] = {}, {}
        for stage in STAGES:
            a, b = outcomes["aligned"][stage], outcomes[name][stage]
            after, before = a["values"][mask, 0], b["values"][mask, 0]
            paired[name][stage] = dict(rank1_delta=original_run._pair_delta(a, b, mask, 0), mAP_delta=original_run._pair_delta(a, b, mask, 1),
                                      recovered=int(np.sum((before == 0) & (after == 1))), regressed=int(np.sum((before == 1) & (after == 0))))
            intervals[name][stage] = ranking.identity_bootstrap(a, b, items[:nq], mask)
    graph = shared._digest(pairs)
    report = dict(dataset=args.dataset, phase=args.phase, recipe=state["recipe"], stages=summaries, comparison_split=split,
                  source_index={key: v for key, v in index.items() if key != "masks"},
                  query_count=nq, gallery_count=len(items) - nq, candidate_count=len(pairs), candidate_sha256=graph,
                  fit_pair_count=state["fit_pair_count"], fit_pair_sha256=state["fit_pair_sha256"],
                  weights_sha256=state["context"]["weights_sha256"], reference_model_sha256=state["context"]["reference_model_sha256"],
                  paired_comparisons=paired, paired_intervals=intervals, completion_audit=audit,
                  fit_link_audit=state["fit_link_audit"], link_threshold=state["link_threshold"],
                  fit_completion_audit=state["fit_completion_audit"], fitting_cadence_counts=state["fitting_cadence_counts"],
                  total_seconds=time.monotonic() - started)
    if args.phase == "development":
        report["calibration_trials"] = state["trials"]
    else:
        passed, aim, thresholds = shared._targets(args.dataset, summaries)
        pinned = graph == original_run.OFFICIAL_REFERENCE[args.dataset]["candidate_sha256"]
        report.update(candidate_hash_matches_archive=pinned, target_rank1=thresholds,
                      target_status={key: value and pinned for key, value in passed.items()},
                      aim_status={key: value and pinned for key, value in aim.items()})
    saved = dict(query_names=[Path(row.path).name for row in items[:nq]],
                 gallery_names=[Path(row.path).name for row in items[nq:]],
                 query_identities=torch.tensor([row.pid for row in items[:nq]]),
                 masks={key: torch.from_numpy(value) for key, value in groups.items()},
                 completion={key: {name: torch.from_numpy(values[:nq]) for name, values in plan.items()} for key, plan in plans.items()})
    for key, attribute in (("outcomes", "values"), ("first_positive_ranks", "first_positive_rank"), ("top_rows", "top")):
        saved[key] = {name: {stage: torch.from_numpy(values[attribute]) for stage, values in value.items()}
                      for name, value in outcomes.items()}
    save_tensors(saved, args.output / "per_query.pt", 8_000_000)
    save_json(report, args.output / "results.json")


def run(args):
    start = time.monotonic()
    automatic = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(automatic if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    model, fitting, lock = (args.output / key for key in ("model.pt", "fitting.pt", "recipe.json"))
    if not args.resume and any(path.exists() for path in (model, fitting, lock, args.output / "results.json")):
        raise FileExistsError("Use a fresh output directory or --resume")
    source = args.model or (model if args.resume and model.is_file() else None)
    state = original_run._tensor_state(source) if source else None
    recipe_path = args.recipe or (lock if args.resume and lock.is_file() else None)
    recipe = read_json(recipe_path) if recipe_path else None
    if state is not None:
        if recipe is not None and recipe != state["recipe"]:
            raise ValueError("Model and externally supplied frozen recipes differ")
        recipe = state["recipe"]
    if args.phase == "official" and recipe is None:
        raise ValueError("Official evaluation requires a training-identity frozen recipe")

    rows, index = phase_rows(args.dataset, args.data_root, args.phase)
    suffix = "_development" if args.phase == "development" else ""
    old_path = args.baseline_model or ROOT / "weights" / "pairs" / f"{args.dataset}{suffix}.pt"
    original = original_run._tensor_state(old_path)
    digests = dict(rgb=sha256(args.rgb_weights), surface=sha256(args.depth_weights))
    if original["index"] != index or original["weights_sha256"] != digests or original["recipe"]["settings"] != stable_run.SETTINGS:
        raise ValueError("Original camera graph, checkpoints or registered crop order differ")
    reference_digest = sha256(args.reference_model)
    context = dict(index=index, weights_sha256=digests, original_model_sha256=sha256(old_path),
                   reference_model_sha256=reference_digest, settings=SETTINGS)
    frozen = shared._checked_reference(args, context, original)
    if recipe is not None:
        _check_recipe(args, recipe, frozen, reference_digest)
        if args.iterations is not None and args.iterations != recipe["iterations"]:
            raise ValueError("Fitting iterations are locked by development")
        if args.candidates and list(args.candidates) != recipe["candidates"]:
            raise ValueError("Candidate list is locked by development")
    context.update(candidates=recipe["candidates"] if recipe else list(dict.fromkeys(args.candidates or scorer.GRIDS)),
                   iterations=recipe["iterations"] if recipe else (args.iterations or 16))
    if state is None and args.resume and fitting.is_file():
        state = original_run._tensor_state(fitting)
    if state is not None and state["context"] != context:
        raise ValueError("Restored fitting state uses a different phase, data source or frozen reference")
    if args.phase == "official":
        if lock.is_file() and read_json(lock) != recipe:
            raise ValueError("Output already contains another recipe")
        save_json(recipe, lock)

    rgb, depth = (original_run._extract(args, rows, index, device, task, digests[task]) for task in ("rgb", "surface"))
    if state is None:
        sub = slice(index["fit"])
        fitting_rgb, fitting_depth = (stable_run._subset(payload["features"], sub) for payload in (rgb, depth))
        state = _fit(args, rows[sub], fitting_rgb, fitting_depth, original, device, context["iterations"], recipe["cadence"] if recipe else None)
        state["context"] = context
        save_tensors(state, fitting, 1_000_000)
    if args.phase == "official" and source is None:
        state.update(recipe=recipe, trials=[])
        save_tensors(state, model, 1_000_000)
    indices = evaluation_indices(index)
    items, nq = [rows[i] for i in indices], index["query"]
    eval_rgb, eval_depth = (stable_run._subset(payload["features"], indices) for payload in (rgb, depth))
    distance = ranking.appearance_distance(eval_rgb, device)
    arms, pairs = ranking.make_graph_inputs(distance, items, args.dataset, original["camera_penalty"].numpy(), nq)
    del distance
    cameras = np.array([row.cam for row in items])
    donors = camera_derangement(cameras)
    bank, capacity = pooling.build(eval_rgb, eval_depth, device, donors=donors)
    native = completion._native(eval_rgb, device)
    finished, plans, audit, _, _ = _geometry(items, eval_rgb, eval_depth, bank, native, args.dataset, state["cadence"], nq,
                                              state["link_threshold"], device, donors)
    evidence = completion.pair_deltas(bank, native, finished, pairs, device)
    del native, finished
    reference, old_plane, old_aligned = _reference(eval_rgb, eval_depth, pairs, bank, donors, original, frozen, device)
    del bank
    audit["v3_pool_capacity_max_abs"] = capacity
    audit["donor_geometry_same_camera"] = bool(np.array_equal(cameras, cameras[donors]))
    audit["providers_gallery_only"] = all(np.all(data["provider"][data["weight"] > 0] >= nq) for data in plans.values())
    if not audit["providers_gallery_only"]:
        raise ValueError("An evaluation query supplied an appearance prototype")
    arm = arms["time"]
    print(f"Completed {audit['true_completed_parts']:,} parts before scoring {len(pairs):,} fixed edges", flush=True)
    if args.phase == "development" and source is None:
        selected, trials = _calibrate(args, index, arm, items, evidence, state, reference, frozen, context)
        if recipe is not None and selected != recipe:
            raise ValueError("Resumed calibration chose a different recipe")
        recipe = selected
        state.update(recipe=recipe, trials=trials)
        save_json(recipe, lock)
        save_tensors(state, model, 1_000_000)
        print(f"Locked {recipe['variant']} at {recipe['weight']} for {recipe['selected_stage']}", flush=True)
    corrections = scorer.blend(reference, scorer.predict(recipe["variant"], evidence, state["heads"]), recipe["weight"])
    outcomes = shared._evaluate(arm, items, nq, corrections)
    outcomes.update(v3_reference=outcomes["no_completion"], image=stable_run._reference(arms["image"], items, nq),
                    time=stable_run._reference(arm, items, nq), original_planar=stable_run._assess(arm, old_plane, items, nq),
                    original_aligned=stable_run._assess(arm, old_aligned, items, nq))
    _report(args, items, index, outcomes, state, audit, plans, pairs, start)
    print(f"Wrote {args.output / 'results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--phase", choices=("development", "official"), required=True)
    for name in ("data-root", "rgb-weights", "depth-weights", "output", "reference-model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("recipe", "model", "baseline-model", "rgb-cache", "surface-cache"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--candidates", nargs="+", choices=scorer.GRIDS)
    for key, old in (("workers", 4), ("threads", 4), ("rgb-batch", 32), ("depth-batch", 16), ("iterations", None)):
        parser.add_argument(f"--{key}", type=int, default=old)
    args = parser.parse_args()
    if (args.workers < 0 or min(args.threads, args.rgb_batch, args.depth_batch) < 1 or
        (args.iterations is not None and args.iterations < 1) or (args.model and args.resume)):
        parser.error("Use valid batches and one restoration mode")
    if args.phase == "official" and (args.candidates or not (args.recipe or args.model or args.resume)):
        parser.error("Official evaluation requires a frozen training recipe")
    if args.phase == "development" and args.recipe:
        parser.error("Development selects a recipe from original training identities")
    run(args)


if __name__ == "__main__":
    main()
