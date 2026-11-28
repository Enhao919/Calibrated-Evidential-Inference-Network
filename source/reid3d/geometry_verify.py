"""Verify appearance correspondences with stable 3D relations and depth layers."""
from __future__ import annotations

import numpy as np
import torch

from .surface_match import build_bank as base_bank, _partial_transport


PAIR_BATCH = 384
EPS = 1e-6
PLANE_NAMES = ("match_coverage","texture","semantics","texture_preference",
               "local_planar_agreement","local_planar_preference",
               "global_planar_agreement","global_planar_preference")
RELATION_NAMES = ("local_3d_agreement_change","local_3d_preference_change",
                  "global_3d_agreement_change","global_3d_preference_change")
LAYER_NAMES = ("depth_layer_coverage_change","depth_layer_texture_change",
               "depth_layer_semantics_change","depth_layer_preference_change")
CANDIDATES = ("relations","layers","combined")


def _distances(xyz, capacity):
    distances = torch.cdist(xyz, xyz)
    weights = capacity[...,None]*capacity[:,None,:]
    typical = (distances*weights).sum((1,2))/weights.sum((1,2)).clamp_min(EPS)
    return (distances/typical[:,None,None].clamp_min(.03)).clamp_max(3)


@torch.inference_mode()
def make_bank(rgb, geometry, device, *, donors=None, single_view=False):
    points = geometry["xyz" if single_view else "fused_xyz"].to(device)
    normals = geometry["normals"].to(device)
    valid = geometry["valid"].to(device)
    base = base_bank(rgb["tokens"].to(device),rgb["masks"].to(device),points,normals,valid,
                     mode="texture",include_sites=True)
    sites = base["sites"]
    take = torch.arange(len(points),device=device)[:,None]
    quality = geometry["reliability"].to(device)[take,sites]
    if donors is not None:
        points = points[torch.as_tensor(donors,device=device)]
    xyz = points[take,sites]
    flat = xyz/xyz[...,2:3].clamp_min(EPS)
    masses = base["capacity"].float()
    flat_dist = _distances(flat,masses)
    actual_dist = _distances(xyz,masses)
    radial = torch.cdist(flat[...,:2],flat[...,:2])
    support = radial > 1e-5
    semantic = base["semantic"].float()
    overlap = torch.bmm(semantic,semantic.transpose(1,2)).clamp(0,1)
    local = support * torch.exp(-radial.square()/(2*.12**2)) * (.35+.65*overlap)
    neighbors = local*masses[:,None,:]
    z = xyz[...,2]
    averaged = (neighbors*z[:,None,:]).sum(-1)/neighbors.sum(-1).clamp_min(EPS)
    raised = ((averaged-z)/.30).clamp(0,1)
    return dict(texture=base["texture"],semantic=base["semantic"],capacity=base["capacity"],
                quality=quality.half(),plane=flat_dist.half(),real=actual_dist.half(),
                local=local.half(),global_support=support,raised=raised.half())


def _mean(value, mass):
    return (value*mass).sum((-2,-1))/mass.sum((-2,-1)).clamp_min(EPS)


def _plan_summary(plan, original, texture, semantic):
    coverage = plan.sum((-2,-1))/original.sum((-2,-1)).sqrt().clamp_min(EPS)
    aligned = _mean(texture,plan)
    semantics = _mean(semantic,plan)
    return torch.stack((coverage,aligned,semantics,aligned-_mean(texture,original)),dim=1)


def _relations(plan, da, db, a, b):
    """Expected squared edge-length error under fixed RGB correspondences."""
    b = b.transpose(-1,-2)
    left = torch.bmm(a,plan)
    denominator = torch.bmm(left,b)
    numerator = torch.bmm(torch.bmm(a*da.square(),plan),b)
    numerator += torch.bmm(left,b*db.transpose(-1,-2).square())
    numerator -= 2*torch.bmm(torch.bmm(a*da,plan),b*db.transpose(-1,-2))
    reliable = denominator > EPS
    agreement = torch.exp(-numerator.clamp_min(0)/denominator.clamp_min(EPS)) * reliable
    mass = plan*reliable
    marginal = plan.sum(-1,keepdim=True)*plan.sum(-2,keepdim=True)
    corr = _mean(agreement,mass)
    diff = corr-_mean(agreement,marginal*reliable)
    return torch.stack((corr,diff),dim=1)


def _pair_block(bank,pairs,gate):
    first,second=pairs.sort(dim=1).values.unbind(1)
    a={k:v[first].float() for k,v in bank.items()}
    b={k:v[second].float() for k,v in bank.items()}
    texture=torch.bmm(a["texture"],b["texture"].transpose(1,2)).clamp(-1,1)
    semantic=torch.bmm(a["semantic"],b["semantic"].transpose(1,2)).clamp(0,1)
    cap,other=a["capacity"],b["capacity"]
    outer=cap[...,None]*other[:,None,:]
    profit=texture-.52+.12*(semantic-.5)
    plan=_partial_transport(profit,cap,other)
    original=_plan_summary(plan,outer,texture,semantic)
    if gate:
        confident=(a["quality"][...,None]*b["quality"][:,None,:]).sqrt()
        filtered=plan*confident
        trust=(filtered.sum((1,2))/plan.sum((1,2)).clamp_min(EPS))[:,None]
    else:
        filtered=plan
        trust=1
    plane,relations=[],[]
    for name in ("local","global_support"):
        ma,mb=a[name],b[name]
        plane.append(_relations(plan,a["plane"],b["plane"],ma,mb))
        same=_relations(filtered,a["plane"],b["plane"],ma,mb) if gate else plane[-1]
        real=_relations(filtered,a["real"],b["real"],ma,mb)
        relations.append((real-same)*trust)
    qa,qb=(a["quality"],b["quality"]) if gate else (1,1)
    filtered_cap=cap*(1-.6*qa*a["raised"])
    filtered_other=other*(1-.6*qb*b["raised"])
    layer_plan=_partial_transport(profit,filtered_cap,filtered_other)
    layer=_plan_summary(layer_plan,outer,texture,semantic)-original
    return torch.cat((original,*plane,*relations,layer),dim=1)


@torch.inference_mode()
def pair_features(bank,pairs,*,gate=True):
    device=bank["texture"].device
    out=torch.empty((len(pairs),len(PLANE_NAMES)+len(RELATION_NAMES)+len(LAYER_NAMES)),device="cpu")
    ids=torch.as_tensor(pairs,dtype=torch.long,device=device)
    with torch.autocast(device.type,enabled=False):
        for i in range(0,len(ids),PAIR_BATCH):
            out[i:i+PAIR_BATCH].copy_(_pair_block(bank,ids[i:i+PAIR_BATCH],gate))
    plane,relation,layer=np.split(out.numpy(),(len(PLANE_NAMES),len(PLANE_NAMES)+len(RELATION_NAMES)),axis=1)
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite geometry evidence")
    return plane,dict(relations=relation,layers=layer,combined=np.column_stack((relation,layer)))
