"""Calibrate local depth-aware part matching around a frozen V3 surface checkpoint."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from . import offset_rank, ranking, stable_run
from . import surface_local_features as local
from . import surface_local_rank as scorer
from . import surface_pool_features as v3_features
from . import surface_pool_rank as v3_rank
from . import surface_pool_upgrade as v3
from . import surface_upgrade as common
from .bootstrap import ROOT
from .protocol import DATASETS, evaluation_indices, phase_rows
from .scoring import camera_derangement, training_pairs
from .storage import read_json, save_json, save_tensors, sha256


STAGES = common.STAGES
DUKE_REFERENCE = {"raw": 1944, "reranked": 1949}
SETTINGS = dict(version=1, reference=v3.SETTINGS, features=list(local.FEATURE_NAMES),
                anchors=local.ANCHORS, grid=list(local.GRID), depth_scale=local.DEPTH_RESIDUAL_SCALE,
                roughness_scale=local.LOCAL_EDGE_SCALE, permutation_seed=local.DEPTH_PERMUTATION_SEED,
                fit_offset=scorer.FIT_OFFSET, variants=list(scorer.VARIANTS),
                weight_grid=[list(row) for row in scorer.GRID])
SELECTION_COLUMNS = ("rank_and_map_guard", "rank1_gain", "weakest_fold_rank1_gain", "local_depth_support",
                     "local_depth_map_gain", "weakest_fold_map_gain", "negative_mean_abs_delta")
LOCAL_CONTROLS = ("projected_local", "donor_local", "permuted_local")
MAIN_CONTROLS = ("v3_reference", "fit_plane", "projected_plane", "projected_pool", "shuffled", "depth_permuted",
                 *LOCAL_CONTROLS, "local_depth_only", "reference_trust_only")


def _digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def _checked_reference(args, context, original):
    frozen = common._tensor_state(args.reference_model)
    provided = frozen["context"]
    v3._check_recipe(args, frozen["recipe"], original)
    for key in ("index", "weights_sha256", "original_model_sha256"):
        if provided[key] != context[key]:
            raise ValueError(f"Frozen V3 checkpoint differs in {key}")
    if provided["settings"] != v3.SETTINGS:
        raise ValueError("Use a phase-matched model.pt from the published V3 method")
    return frozen


def _check_recipe(args, recipe, frozen, reference_digest):
    _, dev = phase_rows(args.dataset, args.data_root, "development")
    if (recipe["settings"] != SETTINGS or recipe["dataset"] != args.dataset or
        recipe["development_signature"] != dev["split_signature"] or recipe["development_data_sha256"] != dev["data_sha256"] or
        recipe["reference_recipe"] != frozen["recipe"] or recipe["variant"] not in recipe["candidates"] or
        any(name not in scorer.VARIANTS for name in recipe["candidates"]) or
        recipe["reference_development_sha256"] == "" or
        recipe["selected_stage"] not in STAGES or tuple(recipe["weights"]) not in scorer.GRID or recipe["iterations"] < 1):
        raise ValueError("Use a frozen calibration recipe from the corresponding original training identities")
    if args.phase == "development" and recipe["reference_development_sha256"] != reference_digest:
        raise ValueError("Development used a different phase-matched V3 model")


def _fit(args, rows, rgb, depth, device, original, iterations):
    native = ranking.appearance_distance(rgb, device)
    timed = ranking.add_time(native, rows, args.dataset, original["camera_penalty"].numpy())
    pairs, labels, weights = training_pairs(rows, timed)
    edge = (pairs[:, 0], pairs[:, 1])
    distance, offsets = native[edge], timed[edge]
    del native, timed
    bank, audit = local.build(rgb, depth, device)
    evidence = local.measure(rgb, bank, pairs, distance, device)
    print(f"Fitting local correspondence on {len(pairs):,} original-training pairs", flush=True)
    fitted = scorer.fit(evidence, labels, weights, offsets, iterations)
    return dict(heads=fitted, fit_pair_count=len(pairs), fit_pair_sha256=_digest(pairs), fitting_geometry_audit=audit)


def _reference_corrections(rgb, depth, pairs, donors, original, frozen, device):
    plane, structure = v3._shape(rgb, depth, pairs, device)
    _, shuffled = v3._shape(rgb, depth, pairs, device, donors=donors)
    original_mode = original["recipe"]["variant"]
    old_planar, old_aligned = v3._original(plane, structure[original_mode], original)
    pool, capacity = v3_features.build(rgb, depth, device, donors=donors)
    measured = v3_features.pairs(pool, pairs)
    del pool
    recipe = frozen["recipe"]
    parts = v3_rank.predict(recipe["variant"], frozen["heads"], measured, structure[original_mode], shuffled[original_mode])
    reference = v3_rank.blend(parts, recipe["weights"])
    beta, _, gamma = recipe["weights"]
    reference["projected_donor_pool"] = beta * parts.plane + gamma * parts.donor_shape
    return reference, old_planar, old_aligned, capacity


def _evaluate(arm, items, nq, corrections, names=None):
    return {name: stable_run._assess(arm, corrections[name], items, nq) for name in (names or tuple(corrections))}


def _calibration_score(outcomes, reference, mask, folds, magnitude):
    aligned = outcomes["aligned"]
    delta = common._pair_delta
    ranks = {stage: delta(aligned[stage], reference[stage], mask, 0) for stage in STAGES}
    maps = [delta(aligned[stage], reference[stage], mask, 1) for stage in STAGES]
    guard = int(min(ranks.values()) >= -.005 and min(maps) >= -.003)
    scores = {}
    for stage in STAGES:
        local_ap = min(delta(aligned[stage], outcomes[name][stage], mask, 1) for name in LOCAL_CONTROLS)
        local_rank = min(delta(aligned[stage], outcomes[name][stage], mask, 0) for name in LOCAL_CONTROLS)
        fold_rank = min(delta(aligned[stage], reference[stage], fold, 0) for fold in folds)
        fold_map = min(delta(aligned[stage], reference[stage], fold, 1) for fold in folds)
        scores[stage] = [guard, ranks[stage], fold_rank, int(local_ap > 0 and local_rank >= 0), local_ap, fold_map, -magnitude]
    stage = max(scores, key=scores.get)
    return stage, scores[stage], scores


def _calibrate(args, index, arm, items, measured, fitted, reference, ref_model, ref_sha, candidates, iterations):
    selected = np.asarray(index["masks"]["calibration"], dtype=bool)
    arm, items = common._query_subset(arm, items, selected)
    nq = int(selected.sum())
    calibration = np.ones(nq, dtype=bool)
    folds = stable_run.calibration_masks(items, calibration)
    groups = dict(calibration=calibration, fold_1=folds[0], fold_2=folds[1])
    baseline = stable_run._assess(arm, reference["aligned"], items, nq)
    trials = []
    for name in candidates:
        parts = scorer.predict(name, fitted, measured)
        for weights in scorer.GRID:
            corrections = scorer.corrections(reference, parts, weights)
            outcomes = _evaluate(arm, items, nq, corrections, ("aligned", *LOCAL_CONTROLS))
            difference = (corrections["aligned"] - reference["aligned"])[arm["projection"]]
            stage, score, full = _calibration_score(outcomes, baseline, calibration, folds, float(np.abs(difference).mean()))
            trial = dict(variant=name, selected_stage=stage, weights=list(weights), score=score, stage_scores=full,
                         metrics={key: common._summaries(value, groups) for key, value in outcomes.items()})
            trials.append(trial)
            print(f"Calibration {name}, {weights}, {stage}: {score}", flush=True)
    choice = max(trials, key=lambda trial: trial["score"])
    recipe = {key: choice[key] for key in ("variant", "selected_stage", "weights")}
    recipe.update(dataset=args.dataset, settings=SETTINGS, candidates=list(candidates), iterations=iterations,
                  development_signature=index["split_signature"], development_data_sha256=index["data_sha256"],
                  reference_recipe=ref_model["recipe"], reference_development_sha256=ref_sha,
                  selection_columns=list(SELECTION_COLUMNS))
    return recipe, trials


def _targets(dataset, result):
    old = result["v3_reference"]["official"]
    new = result["aligned"]["official"]
    thresholds, status, stretch = {}, {}, {}
    for stage in STAGES:
        total, count = new[stage]["valid_queries"], new[stage]["rank1_correct"]
        previous = old[stage]["rank1_correct"]
        if total != old[stage]["valid_queries"]:
            raise ValueError("The candidate and the reference must use the same set of valid queries")
        if dataset == "occluded-duke":
            expected = DUKE_REFERENCE[stage]
            needed = expected + (total + 99) // 100
            aim = expected + (2 * total + 99) // 100
            stage_matches = previous == expected
        else:
            expected = previous
            aim = needed = (976 * total + 999) // 1000
            stage_matches = True
        status[stage] = count >= needed and stage_matches
        stretch[stage] = count >= aim and stage_matches
        thresholds[stage] = dict(valid_queries=total, reference_correct_queries=previous,
                                 published_reference_correct_queries=expected, correct_queries=count,
                                 minimum_correct_queries=needed, aim_correct_queries=aim,
                                 exact_gain_queries=count - previous, exact_gain_percentage_points=100 * (count - previous) / total,
                                 reference_score_matches=stage_matches)
    for table in (status, stretch):
        table.update(either=any(table.values()), both=all(table.values()))
    return status, stretch, thresholds


def _report(args, index, items, pairs, outcomes, state, diagnostics, depth, start):
    nq = index["query"]
    groups = {key: np.asarray(mask, dtype=bool) for key, mask in index["masks"].items()}
    summaries = {key: common._summaries(value, groups) for key, value in outcomes.items()}
    for key, summary in summaries.items():
        for split, forms in summary.items():
            print(f"{key} {split}: " + " | ".join(f"{k} {100*v['rank1']:.3f}/{100*v['mAP']:.3f}" for k, v in forms.items()), flush=True)
    split = "confirmation" if args.phase == "development" else "official"
    chosen = groups[split]
    comparisons, intervals = {}, {}
    values = outcomes["aligned"]
    for name in MAIN_CONTROLS:
        comparisons[name], intervals[name] = {}, {}
        for stage in STAGES:
            a, b = values[stage], outcomes[name][stage]
            before, after = b["values"][chosen, 0], a["values"][chosen, 0]
            comparisons[name][stage] = dict(rank1_delta=common._pair_delta(a, b, chosen, 0), mAP_delta=common._pair_delta(a, b, chosen, 1),
                                            recovered=int(np.sum((before == 0) & (after == 1))),
                                            regressed=int(np.sum((before == 1) & (after == 0))))
            intervals[name][stage] = ranking.identity_bootstrap(a, b, items[:nq], chosen)
    candidate_hash = _digest(pairs)
    report = dict(dataset=args.dataset, phase=args.phase, recipe=state["recipe"], stages=summaries, comparison_split=split,
                  source_index={k: v for k, v in index.items() if k != "masks"},
                  query_count=nq, gallery_count=len(items) - nq, candidate_count=len(pairs), candidate_sha256=candidate_hash,
                  paired_comparisons=comparisons, paired_intervals=intervals,
                  fit_pair_count=state["fit_pair_count"], fit_pair_sha256=state["fit_pair_sha256"],
                  original_model_sha256=state["context"]["original_model_sha256"],
                  reference_model_sha256=state["context"]["reference_model_sha256"],
                  weights_sha256=state["context"]["weights_sha256"], geometry_seconds=depth["seconds"],
                  geometry_peak_gpu_bytes=depth["peak_gpu_bytes"], total_seconds=time.monotonic() - start, **diagnostics)
    if args.phase == "development":
        report["calibration_trials"] = state["trials"]
    else:
        report["target_status"], report["aim_status"], report["target_rank1"] = _targets(args.dataset, summaries)
        candidate_matches = candidate_hash == common.OFFICIAL_REFERENCE[args.dataset]["candidate_sha256"]
        report["candidate_hash_matches_archive"] = candidate_matches
        for key in ("target_status", "aim_status"):
            report[key] = {stage: reached and candidate_matches for stage, reached in report[key].items()}
    evidence = dict(query_names=[Path(item.path).name for item in items[:nq]],
                    query_identities=torch.tensor([item.pid for item in items[:nq]]),
                    masks={key: torch.from_numpy(mask) for key, mask in groups.items()})
    for key, attribute in (("outcomes", "values"), ("first_positive_ranks", "first_positive_rank"), ("top_rows", "top")):
        evidence[key] = {name: {stage: torch.from_numpy(value[attribute]) for stage, value in form.items()}
                         for name, form in outcomes.items()}
    save_tensors(evidence, args.output / "per_query.pt", 8_000_000)
    save_json(report, args.output / "results.json")


def run(args):
    start = time.monotonic()
    default = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(default if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    output_model, output_fit, output_recipe = (args.output / name for name in ("model.pt", "fitting.pt", "recipe.json"))
    if not args.resume and any(p.exists() for p in (output_model, output_fit, output_recipe, args.output / "results.json")):
        raise FileExistsError("Use a fresh output directory or --resume")
    source = args.model or (output_model if args.resume and output_model.is_file() else None)
    state = common._tensor_state(source) if source else None
    recipe_path = args.recipe or (output_recipe if args.resume and output_recipe.is_file() else None)
    recipe = read_json(recipe_path) if recipe_path else None
    if state is not None:
        if recipe is not None and recipe != state["recipe"]:
            raise ValueError("Recipe and selected checkpoint disagree")
        recipe = state["recipe"]
    if args.phase == "official" and recipe is None:
        raise ValueError("Official evaluation requires a frozen development recipe")

    rows, index = phase_rows(args.dataset, args.data_root, args.phase)
    digests = dict(rgb=sha256(args.rgb_weights), surface=sha256(args.depth_weights))
    suffix = "_development" if args.phase == "development" else ""
    original_path = args.baseline_model or ROOT / "weights" / "pairs" / f"{args.dataset}{suffix}.pt"
    original = common._tensor_state(original_path)
    if original["index"] != index or original["weights_sha256"] != digests or original["recipe"]["settings"] != stable_run.SETTINGS:
        raise ValueError("Phase appearance, surfaces, or registered camera/time graph checkpoint mismatch")
    reference_digest = sha256(args.reference_model)
    context = dict(settings=SETTINGS, index=index, weights_sha256=digests,
                   original_model_sha256=sha256(original_path), reference_model_sha256=reference_digest)
    frozen = _checked_reference(args, context, original)
    if recipe is not None:
        _check_recipe(args, recipe, frozen, reference_digest)
        if args.iterations is not None and args.iterations != recipe["iterations"]:
            raise ValueError("The original development fitting iteration limit is frozen")
        if args.candidates and list(args.candidates) != recipe["candidates"]:
            raise ValueError("Development candidates are frozen by the recipe")
    iterations = recipe["iterations"] if recipe is not None else (args.iterations or 16)
    candidates = tuple(recipe["candidates"]) if recipe else tuple(dict.fromkeys(args.candidates or scorer.VARIANTS))
    context.update(iterations=iterations, candidates=list(candidates), reference_recipe=frozen["recipe"])
    if state is None and args.resume and output_fit.is_file():
        state = common._tensor_state(output_fit)
    if state is not None and state["context"] != context:
        raise ValueError("Phase, reference model, identities or fitted settings differ")
    if args.phase == "official":
        if output_recipe.is_file() and read_json(output_recipe) != recipe:
            raise ValueError("Output precontains another frozen recipe")
        save_json(recipe, output_recipe)

    rgb, depth = (common._extract(args, rows, index, device, task, digests[task]) for task in ("rgb", "surface"))
    if state is None:
        fit = slice(index["fit"])
        fitting_rgb, fitting_depth = (stable_run._subset(payload["features"], fit) for payload in (rgb, depth))
        state = _fit(args, rows[fit], fitting_rgb, fitting_depth, device, original, iterations)
        state.update(context=context)
        save_tensors(state, output_fit, 1_000_000)
    if args.phase == "official" and source is None:
        state.update(recipe=recipe, trials=[])
        save_tensors(state, output_model, 1_000_000)

    order = evaluation_indices(index)
    items = [rows[i] for i in order]
    nq = index["query"]
    eval_rgb, eval_depth = (stable_run._subset(payload["features"], order) for payload in (rgb, depth))
    native = ranking.appearance_distance(eval_rgb, device)
    arms, pairs = ranking.make_graph_inputs(native, items, args.dataset, original["camera_penalty"].numpy(), nq)
    native_edges = native[pairs[:, 0], pairs[:, 1]]
    del native
    cameras = np.array([row.cam for row in items])
    donors = camera_derangement(cameras)
    reference, old_planar, old_aligned, capacity_error = _reference_corrections(eval_rgb, eval_depth, pairs, donors, original, frozen, device)
    bank, diagnostics = local.build(eval_rgb, eval_depth, device, donors=donors)
    measured = local.measure(eval_rgb, bank, pairs, native_edges, device)
    del bank
    arm = arms["time"]
    print(f"Measured local geometry and frozen V3 on {len(pairs):,} fixed candidate edges", flush=True)
    if args.phase == "development" and source is None:
        locked, trials = _calibrate(args, index, arm, items, measured, state["heads"], reference, frozen, reference_digest, candidates, iterations)
        if recipe is not None and recipe != locked:
            raise ValueError("Resumed fit picked a different development recipe")
        recipe = locked
        state.update(recipe=recipe, trials=trials)
        save_json(recipe, output_recipe)
        save_tensors(state, output_model, 1_000_000)
        print(f"Locked {recipe['variant']} {recipe['weights']} for {recipe['selected_stage']}", flush=True)

    parts = scorer.predict(recipe["variant"], state["heads"], measured)
    outcomes = _evaluate(arm, items, nq, scorer.corrections(reference, parts, recipe["weights"]))
    outcomes.update(image=stable_run._reference(arms["image"], items, nq),
                    time=stable_run._reference(arm, items, nq),
                    original_planar=stable_run._assess(arm, old_planar, items, nq),
                    original_aligned=stable_run._assess(arm, old_aligned, items, nq),
                    v3_reference=stable_run._assess(arm, reference["aligned"], items, nq),
                    v3_projected_pool=stable_run._assess(arm, reference["projected_pool"], items, nq),
                    v3_donor=stable_run._assess(arm, reference["shuffled"], items, nq))
    used = arm["projection"]
    shape_score = recipe["weights"][1] * parts.real[used]
    diagnostics.update(fitting_geometry_audit=state["fitting_geometry_audit"], reference_pool_capacity_max_abs=capacity_error,
                       flat_max_abs=0., actual_nonzero_fraction=float(np.mean(shape_score != 0)),
                       local_depth_abs_correction_quantiles=np.percentile(np.abs(shape_score), (10, 50, 90)).tolist(),
                       depth_trust_quantiles=np.percentile(parts.trust[used], (10, 50, 90)).tolist(),
                       different_camera_donor_count=int(np.sum(cameras != cameras[donors])),
                       donor_distinct_crop_fraction=float(np.mean(donors != np.arange(len(items)))))
    _report(args, index, items, pairs, outcomes, state, diagnostics, depth, start)
    print(f"Wrote {args.output / 'results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--phase", choices=("development", "official"), required=True)
    for key in ("data-root", "rgb-weights", "depth-weights", "reference-model", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("recipe", "model", "baseline-model", "rgb-cache", "surface-cache"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--candidates", nargs="+", choices=scorer.VARIANTS)
    for key, default in (("workers", 4), ("threads", 4), ("rgb-batch", 32), ("depth-batch", 16), ("iterations", None)):
        parser.add_argument(f"--{key}", type=int, default=default)
    args = parser.parse_args()
    if (args.workers < 0 or min(args.threads, args.rgb_batch, args.depth_batch) < 1 or
        (args.iterations is not None and args.iterations < 1) or (args.resume and args.model)):
        parser.error("Use valid batch sizes, worker counts and one resume mode")
    if args.phase == "development" and args.recipe:
        parser.error("Development must select a recipe or resume its own checkpoint")
    if args.phase == "official" and (args.candidates or not (args.recipe or args.model or args.resume)):
        parser.error("Official evaluation needs a training-only frozen recipe")
    run(args)


if __name__ == "__main__":
    main()
