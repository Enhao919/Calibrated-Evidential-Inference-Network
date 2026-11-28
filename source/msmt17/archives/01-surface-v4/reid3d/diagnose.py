"""Investigate the previous surface head using original training identities only."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import ranking
from .depth_anything import SOURCE, VIEW_CHECK
from .prepare import make_features
from .protocol import DATASETS, evaluation_indices, phase_rows
from .scoring import correction, geometry_bank, geometry_features, logits, rgb_features
from .storage import read_json, save_json
from .surface_match import FEATURE_NAMES


def quantiles(values):
    values = np.asarray(values)
    return np.percentile(values, (10,50,90)).tolist() if len(values) else []


def closest_held_matches(arm, pairs, rows):
    """Match each held cross-view genuine to a hard impostor from the same camera."""
    nq, width = arm["raw"].shape
    ids = np.array([row.pid for row in rows])
    views = np.array([row.cam for row in rows])
    qi, gi = np.unravel_index(arm["selected"], (nq,width))
    project = arm["projection"]
    edges = []
    for q in range(nq):
        left, right = np.searchsorted(qi, (q,q+1))
        camera = views[pairs[project[left:right],1]]
        for c in np.unique(camera):
            positions = np.flatnonzero(camera == c) + left
            positives = ids[gi[positions]+nq] == ids[q]
            if positives.any() and (~positives).any():
                p = positions[positives]
                n = positions[~positives]
                pos = p[np.argmin(arm["raw"][q,gi[p]])]
                neg = n[np.argmin(arm["raw"][q,gi[n]])]
                edges.append((q, project[pos], project[neg],
                              float(arm["raw"][q,gi[neg]]-arm["raw"][q,gi[pos]])))
    if not edges:
        raise ValueError("No held same-target-camera genuine/impostor comparisons")
    out = np.asarray(edges)
    return out[:, :3].astype(np.int64).T, out[:, 3]


def diagnose(args):
    device = torch.device(args.device)
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    rows,index = phase_rows(args.dataset,args.data_root,"development")
    if any(Path(r.path).parent.name != "bounding_box_train" for r in rows):
        raise ValueError("The diagnostic must only read original training images")
    rgb = make_features("rgb",rows,index,args.rgb_weights,device,args.rgb_batch,args.workers)
    geo = make_features("surface",rows,index,args.depth_weights,device,args.depth_batch,args.workers,mirror=True)
    state = torch.load(args.previous_head,map_location="cpu",weights_only=True)
    recipe = read_json(args.previous_recipe)
    if (state["version"] != 4 or recipe["version"] != 4 or not state["fit_complete"] or
            state["identity"] != index or state["geometry_source"] != SOURCE or
            state["weights_sha256"] != {"rgb":rgb["weights_sha256"],"surface":geo["weights_sha256"]}):
        raise ValueError("The comparison must replay the exact previous development inputs")
    take = evaluation_indices(index)
    rows = [rows[i] for i in take]
    rgb = {k:v[take] for k,v in rgb["features"].items()}
    geometry = {k:v[take] for k,v in geo["features"].items()}
    nq = index["query"]
    native = ranking.appearance_distance(rgb,device)
    arms,pairs = ranking.make_graph_inputs(native,rows,args.dataset,state["camera_penalty"].numpy(),nq)
    arm = arms["time"]
    common = rgb_features(rgb,pairs,native,device)
    del native,arms
    masks = {k:np.asarray(v,dtype=bool) for k,v in index["masks"].items()}
    maps,support = {},{}
    for mode in ("aligned","planar","texture","points_only"):
        bank=geometry_bank(rgb,geometry,device,mode)
        maps[mode]=geometry_features(bank,pairs,mode)
        mass = bank["capacity"].float()
        support[mode] = ((mass[...,None]*bank["shape_support"].float()).sum((0,1))/
                         mass.sum().clamp_min(1e-6)).cpu().numpy().tolist()
        print(f"Replayed previous {mode}",flush=True)
        del bank
    heads = state["heads"][recipe["selected_objective"]]
    score = lambda x,h: logits(np.column_stack((common,x)),heads[h])
    reference = score(maps["texture"],"texture")
    aligned = score(maps["aligned"],"aligned")
    plane_locked = score(maps["planar"],"aligned")
    plane_refit = score(maps["planar"],"planar")
    without_normals = score(maps["points_only"],"points_only")
    alpha = recipe["selected_alpha"]
    scores = dict(time=(arm["raw"],arm["reranked"]),
                  real=ranking.blend_scores(arm,correction(aligned,reference),alpha),
                  plane_same_head=ranking.blend_scores(arm,correction(plane_locked,reference),alpha),
                  plane_refit=ranking.blend_scores(arm,correction(plane_refit,reference),alpha),
                  points_only_refit=ranking.blend_scores(arm,correction(without_normals,reference),alpha))
    theta = heads["aligned"]["theta"].numpy()[-len(FEATURE_NAMES):]
    scale = heads["aligned"]["scale"].numpy()[-len(FEATURE_NAMES):]
    # Exact additive logit change from swapping a single real field to its planar value.
    channel_change=(maps["planar"]-maps["aligned"])*(theta/scale)[None,:]
    np.testing.assert_allclose(channel_change.sum(1),plane_locked-aligned,rtol=1e-5,atol=1e-6)
    order=np.argsort(np.abs(channel_change).mean(0))[-3:][::-1]
    for i in order:
        scores["replace_"+FEATURE_NAMES[i]]=ranking.blend_scores(
            arm,correction(aligned+channel_change[:,i],reference),alpha)
    outcomes={}
    for name,result in scores.items():
        outcomes[name]={}
        for stage,matrix in zip(("raw","reranked"),result,strict=True):
            assessed = ranking.assess(matrix,rows,nq)
            outcomes[name][stage] = {split:ranking.summarize(assessed,mask) for split,mask in masks.items()}
    foreground=rgb["masks"].float().sum(1)
    visible=foreground > .4
    reliability=geometry["reliability"]
    frame_quality=(reliability*visible).sum(1)/visible.sum(1).clamp_min(1)
    pair_quality=np.min(frame_quality[pairs].numpy(),axis=1)
    (query,pos,neg),gap=closest_held_matches(arm,pairs,rows)
    quality=np.minimum(pair_quality[pos],pair_quality[neg])
    margin_shift = (plane_locked[pos]-plane_locked[neg]) - (aligned[pos]-aligned[neg])
    harder=np.abs(gap) <= .12
    groups={}
    for name,mask in masks.items():
        base=mask[query] & harder
        group={}
        for level,select in (("all",base),("low_repeatability",base&(quality<.5)),
                             ("high_repeatability",base&(quality>=.5))):
            values=margin_shift[select]
            group[level]=dict(comparisons=int(len(values)), plane_minus_real_logit_margin_quantiles=quantiles(values),
                              plane_favoured_fraction=float(np.mean(values>0)) if len(values) else None)
        groups[name]=group
    raw_identity = torch.from_numpy(np.array([row.pid for row in rows]))
    different_view = np.array([row.cam for row in rows])
    same_person = (raw_identity[pairs[:,0]]==raw_identity[pairs[:,1]]).numpy()
    assert np.all(different_view[pairs[:,0]] != different_view[pairs[:,1]])
    report=dict(dataset=args.dataset,source_index=index,prior_recipe=recipe,geometry_source=SOURCE,view_check=VIEW_CHECK,
                flavour="Previous version replay on original training identities only",stages=outcomes,
                feature_logit_shift={name:dict(mean_abs=float(np.abs(channel_change[:,i]).mean()),
                                          genuine_mean=float(channel_change[same_person,i].mean()),
                                          impostor_mean=float(channel_change[~same_person,i].mean()))
                                     for i,name in enumerate(FEATURE_NAMES)},
                foreground_support=support,seen_crops=len(rows),
                flip_normal_angle_degrees=quantiles(torch.rad2deg(geometry["normal_angle"][visible]).numpy()),
                flip_disparity_residual=quantiles(geometry["disparity_residual"][visible].numpy()),
                hard_same_camera_groups=groups)
    save_json(report,args.output/"diagnosis.json")
    print(f"Wrote {args.output/'diagnosis.json'}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=DATASETS,required=True)
    for name in ("data-root","rgb-weights","depth-weights","previous-head","previous-recipe","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--rgb-batch",type=int,default=192)
    p.add_argument("--depth-batch",type=int,default=128)
    diagnose(p.parse_args())


if __name__ == "__main__":
    main()
