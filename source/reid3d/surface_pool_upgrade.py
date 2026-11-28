"""Select bounded corrections from depth-connected visual token prototypes."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from . import geometry_verify, offset_rank, ranking, stable_run
from . import surface_pool_features as pooling
from . import surface_pool_rank as scorer
from . import surface_upgrade as common
from .bootstrap import ROOT
from .protocol import DATASETS, evaluation_indices, phase_rows
from .scoring import camera_derangement, training_pairs
from .storage import read_json, save_json, save_tensors, sha256


SETTINGS = dict(version=1, reference=stable_run.SETTINGS, pool_features=list(pooling.FEATURE_NAMES),
                grid=list(pooling.GRID), log_depth_scale=pooling.LOG_DEPTH_SCALE, steps=pooling.RESTART_STEPS,
                permuted_seed=pooling.PERMUTATION_SEED, plane_offset_fraction=scorer.PLANE_OFFSET_FRACTION,
                candidates={name: [list(row) for row in grid] for name, grid in scorer.GRIDS.items()})
SELECTION_COLUMNS = ("rank_and_map_guard", "rank1_delta", "lowest_fold_rank1_delta", "pool_direction",
                     "lowest_pool_control_map_delta", "lowest_fold_map_delta", "negative_mean_correction")
POOL_CONTROLS = ("projected_pool", "depth_permuted", "geometry_only")


def _shape(rgb, depth, pairs, device, donors=None):
    bank = geometry_verify.make_bank(rgb, depth, device, donors=donors)
    return geometry_verify.pair_features(bank, pairs)


def _fit(args, rows, rgb, depth, device, original, iterations):
    native = ranking.appearance_distance(rgb, device)
    timed = ranking.add_time(native, rows, args.dataset, original["camera_penalty"].numpy())
    del native
    pairs, labels, weights = training_pairs(rows, timed)
    indices = timed[pairs[:, 0], pairs[:, 1]]
    del timed
    bank, capacity_error = pooling.build(rgb, depth, device)
    evidence = pooling.pairs(bank, pairs)
    del bank
    _, old = _shape(rgb, depth, pairs, device)
    print(f"Fitting depth prototypes on {len(pairs):,} original-training pairs", flush=True)
    fit = scorer.fit(evidence, old[original["recipe"]["variant"]], labels, weights, indices, iterations)
    return fit, len(pairs), hashlib.sha256(pairs.tobytes()).hexdigest(), capacity_error


def _check_recipe(args, recipe, original):
    _, development = phase_rows(args.dataset, args.data_root, "development")
    if (recipe["settings"] != SETTINGS or recipe["dataset"] != args.dataset or
        recipe["development_signature"] != development["split_signature"] or
        recipe["development_data_sha256"] != development["data_sha256"] or
        recipe["original_recipe"] != original["recipe"] or recipe["variant"] not in recipe["candidates"] or
        any(name not in scorer.GRIDS for name in recipe["candidates"]) or recipe["iterations"] < 1 or
        recipe["selected_stage"] not in common.STAGES or
        tuple(recipe["weights"]) not in scorer.GRIDS[recipe["variant"]] or recipe["weights"] !=
        [recipe["plane_weight"], recipe["pool_weight"], recipe["geometry_weight"]]):
        raise ValueError("Invalid frozen recipe or original-development crop order")


def _original(plane, shape, state):
    recipe = state["recipe"]
    reference_plane = recipe["plane_weight"] * offset_rank.correction(plane, state["plane_head"])
    reference_geom = recipe["geometry_weight"] * offset_rank.correction(shape, state["geometry_heads"][recipe["variant"]])
    return reference_plane, reference_plane + reference_geom


def _assess(arm, items, nq, parts, weights, controls=None):
    correction = scorer.blend(parts, weights)
    names = tuple(correction) if controls is None else controls
    return {name: stable_run._assess(arm, correction[name], items, nq) for name in names}


def _score(outcomes, baseline, calibration, folds, magnitude):
    aligned = outcomes["aligned"]
    ranks = {stage: common._pair_delta(aligned[stage], baseline[stage], calibration, 0) for stage in common.STAGES}
    maps = {stage: common._pair_delta(aligned[stage], baseline[stage], calibration, 1) for stage in common.STAGES}
    guard = int(min(ranks.values()) >= -.005 and min(maps.values()) >= -.003)
    scores = {}
    for stage in common.STAGES:
        rank_gain = min(common._pair_delta(aligned[stage], baseline[stage], fold, 0) for fold in folds)
        map_gain = min(common._pair_delta(aligned[stage], baseline[stage], fold, 1) for fold in folds)
        depth = ("projected_pool", "depth_permuted", "shuffled")
        specificity = min(common._pair_delta(aligned[stage], outcomes[name][stage], calibration, 1) for name in depth)
        direction = min(common._pair_delta(aligned[stage], outcomes[name][stage], calibration, 0) for name in depth)
        scores[stage] = [guard, ranks[stage], rank_gain, int(direction >= 0 and specificity > 0),
                         specificity, map_gain, -magnitude]
    stage = max(scores, key=scores.get)
    return stage, scores[stage], scores


def _calibrate(args, arm, items, index, measured, shape, wrong, original, original_correction, fitted, choices, iterations):
    mask = np.asarray(index["masks"]["calibration"], dtype=bool)
    arm, items = common._query_subset(arm, items, mask)
    nq = int(mask.sum())
    calibration = np.ones(nq, dtype=bool)
    folds = stable_run.calibration_masks(items, calibration)
    masks = dict(calibration=calibration, fold_1=folds[0], fold_2=folds[1])
    baseline = stable_run._assess(arm, original_correction, items, nq)
    trials = []
    for name in choices:
        parts = scorer.predict(name, fitted, measured, shape, wrong)
        for weights in scorer.GRIDS[name]:
            measured_arms = ("aligned", "shuffled", "depth_permuted", "projected_pool")
            outcomes = _assess(arm, items, nq, parts, weights, measured_arms)
            correction = scorer.blend(parts, weights)["aligned"][arm["projection"]]
            stage, score, per_stage = _score(outcomes, baseline, calibration, folds, float(np.abs(correction).mean()))
            trials.append(dict(variant=name, selected_stage=stage, weights=list(weights), score=score,
                               stage_scores=per_stage, metrics={key: common._summaries(value, masks) for key, value in outcomes.items()}))
            print(f"Calibration {name} {weights} {stage}: {score}", flush=True)
    winner = max(trials, key=lambda x: x["score"])
    recipe = {key: winner[key] for key in ("variant", "selected_stage", "weights")}
    recipe.update(settings=SETTINGS, dataset=args.dataset, original_recipe=original["recipe"],
                  candidates=list(choices), iterations=iterations, selection_columns=list(SELECTION_COLUMNS),
                  plane_weight=winner["weights"][0], pool_weight=winner["weights"][1], geometry_weight=winner["weights"][2],
                  development_signature=index["split_signature"], development_data_sha256=index["data_sha256"])
    return recipe, trials


def _pool_intervals(outcomes, items, index):
    split = "confirmation" if index["phase"] == "development" else "official"
    mask = np.asarray(index["masks"][split], dtype=bool)
    evidence = {}
    for name in POOL_CONTROLS:
        evidence[name] = {}
        for stage in common.STAGES:
            aligned, reference = outcomes["aligned"][stage], outcomes[name][stage]
            evidence[name][stage] = dict(rank1_delta=common._pair_delta(aligned, reference, mask, 0),
                                         mAP_delta=common._pair_delta(aligned, reference, mask, 1),
                                         paired_interval=ranking.identity_bootstrap(aligned, reference, items[:len(mask)], mask))
    return evidence


def run(args):
    started = time.monotonic()
    prefer_gpu = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(prefer_gpu if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    model_file, fit_file, recipe_file = (args.output / name for name in ("model.pt", "fitting.pt", "recipe.json"))
    if not args.resume and any(path.exists() for path in (model_file, fit_file, recipe_file, args.output / "results.json")):
        raise FileExistsError("Use a free output path or --resume")
    source = args.model or (model_file if args.resume and model_file.is_file() else None)
    state = common._tensor_state(source) if source else None
    read_recipe = args.recipe or (recipe_file if args.resume and recipe_file.is_file() else None)
    recipe = read_json(read_recipe) if read_recipe else None
    if state is not None:
        if recipe is not None and state["recipe"] != recipe:
            raise ValueError("Checkpoint recipe differs from the frozen development selection")
        recipe = state["recipe"]
    if args.phase == "official" and recipe is None:
        raise ValueError("Official evaluation needs a frozen original-training recipe")

    model_suffix = "_development" if args.phase == "development" else ""
    original_path = args.baseline_model or ROOT / "weights" / "pairs" / f"{args.dataset}{model_suffix}.pt"
    original = common._tensor_state(original_path)
    original_digest = sha256(original_path)
    if original["recipe"]["settings"] != stable_run.SETTINGS:
        raise ValueError("The baseline heads must use the published camera-time and geometry protocol")
    if recipe is not None:
        _check_recipe(args, recipe, original)
        if args.iterations is not None and args.iterations != recipe["iterations"]:
            raise ValueError("The iteration limit is frozen by development")
        if args.candidates and list(args.candidates) != recipe["candidates"]:
            raise ValueError("The calibration candidates are frozen by development")
    choices = tuple(recipe["candidates"]) if recipe else tuple(dict.fromkeys(args.candidates or scorer.GRIDS))
    iterations = recipe["iterations"] if recipe else (args.iterations or 16)
    rows, index = phase_rows(args.dataset, args.data_root, args.phase)
    digests = dict(rgb=sha256(args.rgb_weights), surface=sha256(args.depth_weights))
    if original["index"] != index or original["weights_sha256"] != digests:
        raise ValueError("Use the phase-matched published checkpoints with the registered crop order")
    context = dict(settings=SETTINGS, index=index, original_model_sha256=original_digest,
                   weights_sha256=digests, iterations=iterations, choices=list(choices))
    if state is None and args.resume and fit_file.is_file():
        state = common._tensor_state(fit_file)
    if state is not None and state["context"] != context:
        raise ValueError("Saved fitting state uses different inputs or parameters")
    if args.phase == "official":
        if recipe_file.is_file() and read_json(recipe_file) != recipe:
            raise ValueError("The output already has a different frozen recipe")
        save_json(recipe, recipe_file)

    rgb, depth = (common._extract(args, rows, index, device, task, digests[task]) for task in ("rgb", "surface"))
    if state is None:
        selected = slice(index["fit"])
        fitting_rgb, fitting_depth = (stable_run._subset(payload["features"], selected) for payload in (rgb, depth))
        head, count, digest, capacity_error = _fit(args, rows[selected], fitting_rgb, fitting_depth, device, original, iterations)
        state = dict(context=context, heads=head, fit_pair_count=count, fit_pair_sha256=digest, fit_capacity_error=capacity_error)
        save_tensors(state, fit_file, 1_000_000)
    if args.phase == "official" and source is None:
        state.update(recipe=recipe, trials=[])
        save_tensors(state, model_file, 1_000_000)

    eval_ids = evaluation_indices(index)
    items = [rows[i] for i in eval_ids]
    eval_rgb, eval_depth = (stable_run._subset(payload["features"], eval_ids) for payload in (rgb, depth))
    nq = index["query"]
    native = ranking.appearance_distance(eval_rgb, device)
    arms, pairs = ranking.make_graph_inputs(native, items, args.dataset, original["camera_penalty"].numpy(), nq)
    del native
    cameras = np.array([row.cam for row in items])
    donors = camera_derangement(cameras)
    bank, capacity_error = pooling.build(eval_rgb, eval_depth, device, donors=donors)
    measured = pooling.pairs(bank, pairs)
    audit = pooling.audit(eval_rgb, eval_depth, bank, capacity_error, device)
    del bank
    old_plane, original_geometry = _shape(eval_rgb, eval_depth, pairs, device)
    _, donor_geometry = _shape(eval_rgb, eval_depth, pairs, device, donors=donors)
    key = original["recipe"]["variant"]
    old_shape, wrong_shape = original_geometry[key], donor_geometry[key]
    previous_plane, previous_real = _original(old_plane, old_shape, original)
    arm = arms["time"]
    print(f"Measured counterfactual prototypes and original shape on {len(pairs):,} fixed edges", flush=True)
    if args.phase == "development" and source is None:
        picked, trials = _calibrate(args, arm, items, index, measured, old_shape, wrong_shape,
                                    original, previous_real, state["heads"], choices, iterations)
        if recipe is not None and recipe != picked:
            raise ValueError("Resumed calibration differs from its frozen recipe")
        recipe = picked
        state.update(recipe=recipe, trials=trials)
        save_json(recipe, recipe_file)
        save_tensors(state, model_file, 1_000_000)
        print(f"Locked {recipe['variant']} {recipe['weights']} for {recipe['selected_stage']}", flush=True)

    parts = scorer.predict(recipe["variant"], state["heads"], measured, old_shape, wrong_shape)
    outcomes = _assess(arm, items, nq, parts, recipe["weights"])
    outcomes.update(image=stable_run._reference(arms["image"], items, nq), time=stable_run._reference(arm, items, nq),
                    original_planar=stable_run._assess(arm, previous_plane, items, nq),
                    original_aligned=stable_run._assess(arm, previous_real, items, nq))
    fixed_geometry = previous_plane + original["recipe"]["geometry_weight"] * parts.shape
    outcomes["geometry_only_reference"] = stable_run._assess(arm, fixed_geometry, items, nq)
    pool_strength = recipe["pool_weight"] * parts.pool[arm["projection"]]
    if not np.any(pool_strength):
        raise ValueError("Depth-connected pooling must affect the registered candidate scores")
    diagnostics = dict(flat_max_abs=0., actual_nonzero_fraction=float(np.mean(pool_strength != 0)),
                       effective_abs_correction_quantiles=np.percentile(np.abs(pool_strength), (10, 50, 90)).tolist(),
                       wrong_geometry_distinct_crop_fraction=float(np.mean(donors != np.arange(len(items)))),
                       wrong_geometry_same_camera=bool(np.array_equal(cameras, cameras[donors])),
                       prototype_audit=audit, fit_capacity_error=state["fit_capacity_error"],
                       paired_pool_controls=_pool_intervals(outcomes, items, index))
    common._report(args, index, items, pairs, outcomes, state, diagnostics, depth, started, original_digest)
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
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--candidates", choices=scorer.GRIDS, nargs="+")
    for name, default in (("workers", 4), ("threads", 4), ("rgb-batch", 32), ("depth-batch", 16), ("iterations", None)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if (args.workers < 0 or min(args.threads, args.rgb_batch, args.depth_batch) < 1 or
        (args.iterations is not None and args.iterations < 1) or (args.resume and args.model)):
        parser.error("Use valid worker and batch sizes and one replay mode")
    if args.phase == "development" and args.recipe:
        parser.error("Development selects its own recipe")
    if args.phase == "official" and (args.candidates or not (args.recipe or args.model or args.resume)):
        parser.error("Official evaluation needs a frozen development selection")
    run(args)


if __name__ == "__main__":
    main()
