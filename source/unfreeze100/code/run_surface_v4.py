"""Fit surface calibration and evaluate the complete model."""

from dataclasses import replace
from hashlib import sha256 as hash_bytes
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from evaluation_inputs import get_rgb, init_evaluation, pduke_inputs, read_json


def depth_cache(args, rows, phase, device):
    from audit_storage import save_under_budget
    from reid3d.depth_anything import SOURCE, VIEW_CHECK, WEIGHT_SHA256, estimate_points
    from reid3d.storage import sha256

    target = args.root / "cache" / "depth-v2-small" / args.dataset / f"{phase}.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    weights = args.depth_weights
    if sha256(weights) != WEIGHT_SHA256:
        raise ValueError("The pinned Depth Anything V2 weights do not match")
    names = "\n".join(f"{Path(row.path).parent.name}/{Path(row.path).name}" for row in rows)
    identity = dict(ordered_crops_sha256=hash_bytes(names.encode()).hexdigest(), source=SOURCE,
                    view_check=VIEW_CHECK, count=len(rows))
    if target.is_file():
        cached = torch.load(target, weights_only=True, map_location="cpu", mmap=True)
        if cached["identity"] != identity or any(len(v) != len(rows) for v in cached["features"].values()):
            raise ValueError(f"Depth cache does not match the ordered crop list in {target}")
        return cached["features"]
    geometry = estimate_points([row.path for row in rows], weights, device, args.depth_batch, mirror=True)
    save_under_budget(target, dict(identity=identity, features=geometry), args.root)
    print(f"Saved {args.dataset} {phase} two-view depth on {len(rows)} crops", flush=True)
    return geometry


def fit_stable(fit_rows, rgb, depth, dataset, recipe, iterations, device):
    from reid3d import offset_rank, stable_run

    pairs, labels, weights, offsets, planar, surfaces, penalty = stable_run._training_data(
        dataset, fit_rows, rgb, depth, device)
    variant = recipe["variant"]
    plane = offset_rank.fit(planar, labels, weights, offsets, iterations, center=True)
    residual = recipe["plane_weight"] * offset_rank.correction(planar, plane)
    shape = offset_rank.fit(surfaces[variant], labels, weights, offsets+residual, iterations)
    return dict(recipe=recipe, camera_penalty=torch.from_numpy(penalty), plane_head=plane,
                geometry_heads={variant: shape}, pair_count=len(pairs))


def fit_reference(fit_rows, rgb, depth, dataset, recipe, original, device):
    from reid3d import surface_pool_upgrade as v3

    opts = SimpleNamespace(dataset=dataset)
    heads, count, signature, capacity = v3._fit(opts, fit_rows, rgb, depth, device, original, recipe["iterations"])
    return dict(recipe=recipe, heads=heads, pair_count=count, pair_sha256=signature, capacity=capacity)


def fit(args, fit_rows, rgb, depth, dataset, recipe, device):
    from reid3d import surface_completion_upgrade as v4

    reference = recipe["reference_recipe"]
    original = fit_stable(fit_rows, rgb, depth, dataset, reference["original_recipe"], reference["iterations"], device)
    reference_fit = fit_reference(fit_rows, rgb, depth, dataset, reference, original, device)
    opts = SimpleNamespace(dataset=dataset)
    final = v4._fit(opts, fit_rows, rgb, depth, original, device, recipe["iterations"],
                    recipe["cadence"] if args.dataset != "p-duke" else None)
    return dict(completion=final, reference=reference_fit, original=original)


def pduke_links(items, nquery, cameras, frames, step):
    from reid3d.surface_completion_features import temporal_pairs

    known = np.flatnonzero(cameras >= 0)
    meta = [replace(items[i], path=f"crop_c{cameras[i]+1}_f{frames[i]}.jpg", cam=int(cameras[i])) for i in known]
    links, gaps = temporal_pairs(meta, "occluded-duke", step, int((known < nquery).sum()))
    return known[links], gaps


def completed_views(items, nq, dataset, native, rgb, depth, bank, donors, state, device, cams=None, frames=None):
    from reid3d import surface_completion_features as completion
    from reid3d import surface_completion_upgrade as v4

    step, threshold = state["cadence"], state["link_threshold"]
    if cams is None:
        completed, plans, audit, _, _ = v4._geometry(items, rgb, depth, bank, native, dataset, step, nq,
                                                   threshold, device, donors)
        return completed, plans, audit
    links, steps = pduke_links(items, nq, cams, frames, step)
    distance = completion.link_distances(native, links, steps, device)
    providers, trust = completion.trusted_neighbors(len(items), links, distance, threshold)
    qualities, flat_error = completion.part_quality(rgb, depth, bank, device, donors)
    completed, plans = completion.build_views(bank, native, qualities, providers, trust, device)
    audit = completion.audit_plans(plans, providers, trust, flat_error, nq)
    return completed, plans, audit


def score(items, nq, dataset, rgb, depth, trained, device, cams=None, frames=None):
    from reid3d import ranking
    from reid3d import surface_completion_features as completion
    from reid3d import surface_completion_rank as scorer
    from reid3d import surface_completion_upgrade as v4
    from reid3d import surface_pool_features as pooling
    from reid3d.scoring import camera_derangement

    penalty = trained["original"]["camera_penalty"].numpy()
    distances = ranking.appearance_distance(rgb, device)
    if cams is None:
        arms, pairs = ranking.make_graph_inputs(distances, items, dataset, penalty, nq)
        cameras = np.array([row.cam for row in items])
    else:
        from pduke import arm_inputs

        arms, pairs = arm_inputs(distances, nq, cams, frames, penalty)
        cameras = cams
    del distances
    donors = camera_derangement(cameras)
    bank, capacity = pooling.build(rgb, depth, device, donors=donors)
    native = completion._native(rgb, device)
    state = trained["completion"]
    finished, plans, audit = completed_views(items, nq, dataset, native, rgb, depth, bank, donors,
                                            state, device, cams, frames)
    evidence = completion.pair_deltas(bank, native, finished, pairs, device)
    del native, finished
    prior, _, _ = v4._reference(rgb, depth, pairs, bank, donors, trained["original"],
                                                 trained["reference"], device)
    del bank
    audit.update(v3_pool_capacity_max_abs=capacity,
                 donor_geometry_same_camera=bool(np.array_equal(cameras, cameras[donors])),
                 providers_gallery_only=all(np.all(plan["provider"][plan["weight"] > 0] >= nq)
                                            for plan in plans.values()))
    if not audit["providers_gallery_only"]:
        raise ValueError("A query supplied a temporal appearance prototype")
    recipe = trained["recipe"]
    corrections = scorer.blend(prior, scorer.predict(recipe["variant"], evidence, state["heads"]), recipe["weight"])
    raw, reranked = ranking.blend_scores(arms["time"], corrections["aligned"], 1.)
    metrics = {}
    for stage, values in (("raw", raw), ("reranked", reranked)):
        if cams is None:
            outcome = ranking.assess(values, items, nq)
            metrics[stage] = ranking.summarize(outcome, np.ones(nq, dtype=bool))
        else:
            from pduke import measure

            metrics[stage] = measure(values, items[:nq], items[nq:])
    return dict(**metrics, query_count=nq, gallery_count=len(items)-nq, graph=list(ranking.GRAPH),
                candidate_sha256=hash_bytes(pairs.tobytes()).hexdigest(), completion_audit=audit,
                completion_pair_count=state["fit_pair_count"], fit_link_audit=state["fit_link_audit"])


def phases(args):
    from reid3d.protocol import phase_rows, read_dataset

    if args.dataset == "p-duke":
        inputs = pduke_inputs(args)
        return inputs.rows, inputs.recovered, inputs, "occluded-duke"
    known = read_dataset(args.dataset, args.data)["train"]
    _, index = phase_rows(args.dataset, args.data, "development")
    return known, known, index, args.dataset


def test_rows(args):
    if args.dataset == "p-duke":
        from pduke import release_rows

        query, gallery = release_rows(args.data, "test")
        return query+gallery, len(query)
    from reid3d.protocol import phase_rows

    rows, index = phase_rows(args.dataset, args.data, "official")
    return rows[index["fit"]:], index["query"]


@torch.inference_mode()
def run(args):
    from reid3d import surface_completion_upgrade as v4
    from reid3d.depth_anything import WEIGHT_SHA256
    from reid3d.protocol import fingerprint
    from reid3d.storage import save_json, save_tensors, sha256

    train_rows, fit_rows, inputs, dataset = phases(args)
    device, model, cfg, receipt = init_evaluation(args)
    recipe_path = args.recipes / dataset / "recipe.json"
    recipe = read_json(recipe_path)
    if recipe["dataset"] != dataset or recipe["settings"] != v4.SETTINGS:
        raise ValueError("The archived V4 recipe does not match the surface source")
    if args.dataset != "p-duke" and (recipe["development_signature"], recipe["development_data_sha256"]) != (
            inputs["split_signature"], inputs["data_sha256"]):
        raise ValueError("The surface recipe differs from the official training split")
    provenance = dict(appearance_sha256=receipt["checkpoint_sha256"], depth_sha256=WEIGHT_SHA256,
                      recipe_sha256=sha256(recipe_path), fit_rows_sha256=fingerprint(fit_rows))
    if args.dataset == "p-duke":
        provenance["camera_sha256"] = inputs.camera_sha256
    target = args.output / "model.pt"
    if target.is_file():
        trained = torch.load(target, weights_only=True, map_location="cpu")
        if trained["provenance"] != provenance or trained["recipe"] != recipe:
            raise ValueError("Saved surface heads use different appearance weights, recipe or training rows")
    else:
        depth = depth_cache(args, train_rows, "train", device)
        rgb = get_rgb(model, cfg, train_rows, device, with_tokens=True)
        trained = fit(args, fit_rows, rgb, depth, dataset, recipe, device)
        del rgb, depth
        trained.update(provenance=provenance, recipe=recipe)
        save_tensors(trained, target, 8_000_000)
    rows, nq = test_rows(args)
    camera_options = {}
    if args.dataset == "p-duke":
        from pduke import metadata

        cameras, frames = metadata(rows, args.data, inputs.mapping)
        camera_options.update(cams=cameras, frames=frames)
    depth = depth_cache(args, rows, "test", device)
    rgb = get_rgb(model, cfg, rows, device, with_tokens=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    report = score(rows, nq, dataset, rgb, depth, trained, device, **camera_options)
    report.update(dataset=args.dataset, appearance=receipt, provenance=provenance, recipe=recipe,
                  cadence=trained["completion"]["cadence"])
    if camera_options:
        report.update(timed_query_count=int((cameras[:nq] >= 0).sum()),
                      timed_gallery_count=int((cameras[nq:] >= 0).sum()))
    save_json(report, args.output / "results.json")
    for stage in ("raw", "reranked"):
        values = report[stage]
        print(f"{stage}: Rank-1 {100 * values['rank1']:.2f}%, mAP {100 * values['mAP']:.2f}%")
