"""Probe camera-centered geometry and matched-permutation normalization."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from . import geometry_verify as geometry, offset_rank as learner, ranking
from .camera_prior import fit_transition_counts, normalized_penalty
from .depth_anything import SOURCE, VIEW_CHECK
from .prepare import make_features, read_cache
from .protocol import DATASETS, TARGETS, evaluation_indices, phase_rows
from .scoring import training_pairs
from .storage import read_json, save_json, save_tensors, sha256


VERSION = 6
PLANE_WEIGHTS = (0., .004, .012, .03)
GEOMETRY_WEIGHTS = (.004, .012, .03, .06)
RANK1_TOLERANCE = .005
STAGES = ("raw", "reranked")
CANDIDATES = ("centered", "permutation_normalized", "permutation_no_distance_offset")
DONOR_SEEDS = (20261101,20261106,20261119)
SETTINGS = dict(version=VERSION, geometry_source=SOURCE, view_check=VIEW_CHECK,
                plane_grid=list(PLANE_WEIGHTS),geometry_grid=list(GEOMETRY_WEIGHTS),
                candidates=list(CANDIDATES), donor_seeds=list(DONOR_SEEDS), graph=list(ranking.GRAPH),
                score_centering="query by destination camera before fixed blend",
                neighbors=list(ranking.NEIGHBOR_BUDGET),
                time_strength=ranking.TIME_STRENGTH,time_smoothing=ranking.TIME_SMOOTHING,
                rank_tolerance=RANK1_TOLERANCE, training_temperature=learner.TEMPERATURE,ridge=learner.RIDGE)


def _extract(args, rows, index, device):
    if args.rgb_cache:
        rgb=read_cache(args.rgb_cache,index,"rgb",sha256(args.rgb_weights))
    else:
        rgb=make_features("rgb",rows,index,args.rgb_weights,device,args.rgb_batch,args.workers)
    surface=make_features("surface",rows,index,args.depth_weights,device,args.depth_batch,args.workers,mirror=True)
    return rgb,surface


def _subset(data, indices):
    return {key:value[indices] for key,value in data.items()}


def _assess(arm, delta, rows, nq):
    return {name:ranking.assess(value,rows,nq)
            for name,value in zip(STAGES,ranking.blend_scores(arm,delta,1.),strict=True)}


def _reference(arm, rows, nq):
    return {name:ranking.assess(arm[name],rows,nq) for name in STAGES}


def calibration_masks(rows, mask):
    """Split calibration queries by person so a view cannot span the two folds."""
    ids=np.array([row.pid for row in rows[:len(mask)]])
    groups=np.unique(ids[mask])
    if len(groups)<4:
        raise ValueError("Too few original validation identities")
    groups=np.random.default_rng(1121).permutation(groups)
    return mask & np.isin(ids,groups[::2]),mask & np.isin(ids,groups[1::2])


def selection_score(outcome, references, calf, folds, strength):
    changes,rank_changes=[],[]
    for reference in references:
        for stage in STAGES:
            diff=outcome[stage]["values"]-reference[stage]["values"]
            rank_changes.append(float(np.nanmean(diff[calf,0])))
            changes.extend(float(np.nanmean(diff[mask,1])) for mask in folds)
    return [int(min(rank_changes)>=-RANK1_TOLERANCE),min(changes),float(np.mean(changes)),
            float(np.mean(rank_changes)),-strength]


def check_recipe(args, recipe, index):
    if recipe is None:
        if args.phase == "official":
            raise ValueError("Official evaluation needs the locked training-identity recipe")
        return
    _, development=phase_rows(args.dataset,args.data_root,"development")
    if (recipe["settings"] != SETTINGS or recipe["dataset"] != args.dataset or
            recipe["development_signature"] != development["split_signature"] or
            recipe["development_data_sha256"] != development["data_sha256"] or
            recipe["plane_weight"] not in PLANE_WEIGHTS or recipe["geometry_weight"] not in GEOMETRY_WEIGHTS or
            recipe["variant"] not in CANDIDATES):
        raise ValueError("Frozen recipe no longer matches this dataset or experiment")
    if args.phase=="development" and index["data_sha256"]!=recipe["development_data_sha256"]:
        raise ValueError("Recipe was selected on a different development crop order")


def _donor_features(rows, rgb, surf, device, pairs, *, gate=True, seeds=DONOR_SEEDS):
    """Use independent same-camera donors without consulting person identities."""
    views=np.array([r.cam for r in rows])
    for seed in seeds:
        rng=np.random.default_rng(seed)
        donor=np.arange(len(rows))
        for cam in np.unique(views):
            order=rng.permutation(np.flatnonzero(views==cam))
            donor[order]=np.roll(order,1)
        bank=geometry.make_bank(rgb,surf,device,donors=donor)
        yield geometry.pair_features(bank,pairs,gate=gate)[1]["combined"]


def _choose_inputs(real, reference):
    adjusted=real-reference
    return dict(centered=real,permutation_normalized=adjusted,permutation_no_distance_offset=adjusted)


def _center(delta, pairs, rows):
    """Keep geometry from giving a constant bonus to a query and camera group."""
    cameras=np.array([r.cam for r in rows])
    stride=int(cameras.max())+1
    group=pairs[:,0]*stride+cameras[pairs[:,1]]
    total=np.bincount(group,weights=delta)
    counts=np.bincount(group)
    centers=(total[group]/counts[group]).astype(np.float32)
    return delta-centers


def _training_data(dataset, rows, rgb, surf, device):
    counts,support=fit_transition_counts(rows,dataset)
    penalty=normalized_penalty(counts,support,ranking.TIME_SMOOTHING)
    native=ranking.appearance_distance(rgb,device)
    timed=ranking.add_time(native,rows,dataset,penalty)
    del native
    pairs,labels,weight=training_pairs(rows,timed)
    distances=timed[pairs[:,0],pairs[:,1]]
    del timed
    bank=geometry.make_bank(rgb,surf,device)
    plane,structure=geometry.pair_features(bank,pairs)
    del bank
    nuisance=list(_donor_features(rows,rgb,surf,device,pairs,seeds=DONOR_SEEDS[:2]))
    structure=_choose_inputs(structure["combined"],.5*(nuisance[0]+nuisance[1]))
    print(f"Measured {len(pairs):,} original-training candidate pairs",flush=True)
    return pairs,labels,weight,distances,plane,structure,penalty


def run(args):
    start=time.monotonic()
    if args.device=="auto":
        args.device="cuda:0" if torch.cuda.is_available() else "cpu"
    device=torch.device(args.device)
    torch.set_num_threads(args.threads)
    if device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/"model.pt"
    source=args.model or (target if args.resume and target.is_file() else None)
    if target.is_file() and not (args.resume or args.model):
        raise FileExistsError("Use a free output path or --resume")
    restored=torch.load(source,map_location="cpu",weights_only=True) if source else None
    recipe=read_json(args.recipe) if args.recipe else None
    if restored is not None:
        if recipe is not None and restored["recipe"]!=recipe:
            raise ValueError("Saved heads use a different recipe")
        recipe=restored["recipe"]
    rows,index=phase_rows(args.dataset,args.data_root,args.phase)
    check_recipe(args,recipe,index)
    if args.phase=="development" and args.recipe and not (args.model or args.resume):
        raise ValueError("Development must choose a new recipe or resume an existing model")
    rgb,depth=_extract(args,rows,index,device)
    weights_sha=dict(rgb=rgb["weights_sha256"],surface=depth["weights_sha256"])
    if restored is not None and (restored["index"]!=index or restored["weights_sha256"]!=weights_sha):
        raise ValueError("Saved heads require the same phase, image order and frozen assets")
    if args.model:
        plane_head=restored["plane_head"]
        heads=restored["geometry_heads"]
        penalty=restored["camera_penalty"].numpy()
        pair_count=restored["fit_pair_count"]
    else:
        fit=slice(index["fit"])
        train=_training_data(args.dataset,rows[fit],_subset(rgb["features"],fit),
                             _subset(depth["features"],fit),device)
        tp,labels,weight,fit_dist,fit_plane,fit_structure,penalty=train
        plane_head=learner.fit(fit_plane,labels,weight,fit_dist,args.iterations,center=True,
                               previous=restored["plane_head"] if restored else None)
        pair_count=len(tp)
    eval_ids=evaluation_indices(index)
    items=[rows[i] for i in eval_ids]
    image_features=_subset(rgb["features"],eval_ids)
    surfaces=_subset(depth["features"],eval_ids)
    nq=index["query"]
    masks={k:np.asarray(v,dtype=bool) for k,v in index["masks"].items()}
    native=ranking.appearance_distance(image_features,device)
    arms,pairs=ranking.make_graph_inputs(native,items,args.dataset,penalty,nq)
    del native
    bank=geometry.make_bank(image_features,surfaces,device)
    eval_plane,evidence=geometry.pair_features(bank,pairs)
    nuisance=list(_donor_features(items,image_features,surfaces,device,pairs))
    control_reference=.5*(nuisance[0]+nuisance[1])
    evidence=_choose_inputs(evidence["combined"],control_reference)
    shuffled=_choose_inputs(nuisance[2],control_reference)
    print(f"Measured {len(pairs):,} geometric candidate pairs",flush=True)

    pin=learner.correction(eval_plane,plane_head)
    base=_reference(arms["time"],items,nq)
    plane_trials,shape_trials={},{}
    if recipe is None:
        cal=masks["calibration"]
        folds=calibration_masks(items,cal)
        for beta in PLANE_WEIGHTS:
            measurements=_assess(arms["time"],beta*pin,items,nq)
            plane_trials[format(beta,'.3f')]=selection_score(measurements,(base,),cal,folds,beta)
        best_plane=max(plane_trials,key=plane_trials.get)
        beta=float(best_plane)
    else:
        beta=recipe["plane_weight"]
    projected=beta*pin
    planar=_assess(arms["time"],projected,items,nq)
    needed=CANDIDATES if recipe is None else (recipe["variant"],)
    if not args.model:
        offset=fit_dist+beta*learner.correction(fit_plane,plane_head)
        old=restored["geometry_heads"] if restored else {}
        heads={mode:learner.fit(fit_structure[mode],labels,weight,
                                np.zeros_like(offset) if mode=="permutation_no_distance_offset" else offset,
                                args.iterations,
                                previous=old.get(mode)) for mode in needed}
    if recipe is None:
        for variant in needed:
            push=_center(learner.correction(evidence[variant],heads[variant]),pairs,items)
            sham=_center(learner.correction(shuffled[variant],heads[variant]),pairs,items)
            for alpha in GEOMETRY_WEIGHTS:
                assessed=_assess(arms["time"],projected+alpha*push,items,nq)
                swapped=_assess(arms["time"],projected+alpha*sham,items,nq)
                key=f"{variant}:{alpha:.3f}"
                shape_trials[key]=selection_score(assessed,(planar,base,swapped),cal,folds,alpha)
                print(f"Calibration {key}: {shape_trials[key]}",flush=True)
        chosen,alpha=max(shape_trials,key=shape_trials.get).split(":")
        recipe=dict(dataset=args.dataset,settings=SETTINGS,development_signature=index["split_signature"],
                    development_data_sha256=index["data_sha256"], plane_weight=beta, geometry_weight=float(alpha),
                    variant=chosen, selection_columns=["rank_safe","worst_fold_stage_map_delta","mean_map_delta",
                                                       "mean_rank1_delta","negative_weight"])
        save_json(recipe,args.output/"recipe.json")
        print(f"Locked {chosen}, plane={beta}, geometry={alpha}",flush=True)
    if not args.model:
        # Measure the third module with an equal-feature head without the distance offset.
        other_distance=offset if recipe["variant"]=="permutation_no_distance_offset" else np.zeros_like(fit_dist)
        heads["other_offset"]=learner.fit(fit_structure[recipe["variant"]],labels,weight,other_distance,
                                        args.iterations,previous=old.get("other_offset"))
        save_tensors(dict(index=index,weights_sha256=weights_sha,recipe=recipe,camera_penalty=torch.from_numpy(penalty),
                          plane_head=plane_head,geometry_heads=heads,fit_pair_count=pair_count),
                     target,10_000_000)
    chosen=recipe["variant"]
    alpha=recipe["geometry_weight"]
    head=heads[chosen]
    uncentered=learner.correction(evidence[chosen],head)
    geom=_center(uncentered,pairs,items)
    flat=learner.correction(np.zeros_like(evidence[chosen]),head)
    if np.any(flat) or not np.any(geom):
        raise ValueError("The trained branch must respond to geometry and be neutral on its planar control")
    _,untrusted=geometry.pair_features(bank,pairs,gate=False)
    del bank
    changed=list(_donor_features(items,image_features,surfaces,device,pairs,gate=False,seeds=DONOR_SEEDS[:2]))
    untrusted=_choose_inputs(untrusted["combined"],.5*(changed[0]+changed[1]))
    original=geometry.make_bank(image_features,surfaces,device,single_view=True)
    _,single=geometry.pair_features(original,pairs)
    del original
    single=_choose_inputs(single["combined"],control_reference)
    variants={
        "aligned":geom,
        "ungated":_center(learner.correction(untrusted[chosen],head),pairs,items),
        "shuffled":_center(learner.correction(shuffled[chosen],head),pairs,items),
        "single_view":_center(learner.correction(single[chosen],head),pairs,items),
        "uncentered":uncentered,
    }
    if "other_offset" in heads:
        variants["other_offset"]=_center(learner.correction(evidence[chosen],heads["other_offset"]),pairs,items)
    outcomes={"image":_reference(arms["image"],items,nq),"time":base,"planar":planar}
    for name,correction in variants.items():
        outcomes[name]=_assess(arms["time"],projected+alpha*correction,items,nq)
    results={}
    for name,condition in outcomes.items():
        results[name]={split:{form:ranking.summarize(value,mask) for form,value in condition.items()}
                       for split,mask in masks.items()}
        for split,forms in results[name].items():
            print(f"{name} {split}: " + " | ".join(f"{k} {100*v['rank1']:.3f}/{100*v['mAP']:.3f}"
                                                  for k,v in forms.items()),flush=True)
    mask=masks["confirmation" if args.phase=="development" else "official"]
    comparisons=("time","planar",*(name for name in variants if name!="aligned"))
    ci={name:{form:ranking.identity_bootstrap(outcomes["aligned"][form],outcomes[name][form],items[:nq],mask)
              for form in STAGES} for name in comparisons}
    report=dict(dataset=args.dataset,phase=args.phase,source_index={k:v for k,v in index.items() if k!="masks"},
                recipe=recipe,weights_sha256=weights_sha,stages=results,paired_intervals=ci,
                plane_trials=plane_trials,shape_trials=shape_trials,fit_pair_count=pair_count,
                query_count=nq,gallery_count=len(items)-nq,candidate_count=len(pairs),
                candidate_sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),
                actual_nonzero_fraction=float(np.mean(geom!=0)),
                effective_abs_correction_quantiles=(alpha*np.percentile(np.abs(geom),(10,50,90))).tolist(),
                flat_max_abs=float(np.abs(flat).max()), geometry_seconds=depth["seconds"],
                geometry_peak_gpu_bytes=depth["peak_gpu_bytes"], total_seconds=time.monotonic()-start,
                query_changes={form:ranking.errors(outcomes["aligned"][form],outcomes["planar"][form],items)
                               for form in STAGES})
    if args.phase=="official":
        report["target_rank1"]=TARGETS[args.dataset]
        report["target_status"]={form:results["aligned"]["official"][form]["rank1"]>=TARGETS[args.dataset]
                                 for form in STAGES}
        sample=surfaces["fused_xyz"][:nq]
        radius=sample[...,2].amax(1)-sample[...,2].amin(1)
        row=int(torch.argsort(radius,stable=True)[int(.8*(nq-1))])
        save_json(dict(dataset=args.dataset,xyz=sample[row].tolist(),quality=surfaces["reliability"][row].tolist()),
                  args.output/"geometry_example.json")
    save_tensors(dict(query_names=[Path(row.path).name for row in items[:nq]],
                      outcomes={name:{form:torch.from_numpy(x["values"]) for form,x in stage.items()}
                                for name,stage in outcomes.items()}),args.output/"per_query.pt",8_000_000)
    save_json(report,args.output/"results.json")
    print(f"Wrote {args.output/'results.json'}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=DATASETS,required=True)
    p.add_argument("--phase",choices=("development","official"),required=True)
    for name in ("data-root","rgb-weights","depth-weights","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("recipe","model","rgb-cache"):
        p.add_argument("--"+name,type=Path)
    for name,default in (("workers",4),("rgb-batch",32),("depth-batch",16),("threads",4),("iterations",16)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--device",default="auto")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if (args.workers<0 or min(args.rgb_batch,args.depth_batch,args.threads,args.iterations)<1 or
            (args.resume and args.model)):
        p.error("Provide valid workers/batches and only one model loading mode")
    run(args)


if __name__=="__main__":
    main()
