"""Reconstruct a canonical ray surface from frozen Depth Anything V2 Small."""
from pathlib import Path
import math
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .bootstrap import ROOT
from .storage import sha256


WEIGHT_SHA256 = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"
HEIGHT, WIDTH = 280, 140
GRID_HEIGHT, GRID_WIDTH = 16, 8
VERTICAL_FOV_DEGREES = 55.0
DISPARITY_TO_INVERSE_DEPTH = .5
SOURCE = dict(
    estimator="Depth Anything V2 Small",
    weights_sha256=WEIGHT_SHA256,
    upstream_commit="a561b849ebae10a6f5ef49e26c83cbbcd36c71bf",
    input_hw=[HEIGHT, WIDTH],
    grid_hw=[GRID_HEIGHT, GRID_WIDTH],
    vertical_fov_degrees=VERTICAL_FOV_DEGREES,
    disparity_slope=DISPARITY_TO_INVERSE_DEPTH,
)
VIEW_CHECK = dict(crops=["original","horizontal_reflection"], disparity_scale=.35,
                  normal_angle_scale_radians=.60)


def read_rgb(path):
    photo = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError(f"Cannot decode RGB crop {path}")
    photo = cv2.resize(photo, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)


def _rays(sampled):
    tan_half = math.tan(math.radians(VERTICAL_FOV_DEGREES) / 2)
    row = (torch.arange(GRID_HEIGHT, device=sampled.device) + .5) * (2 / GRID_HEIGHT) - 1
    col = (torch.arange(GRID_WIDTH, device=sampled.device) + .5) * (2 / GRID_WIDTH) - 1
    y, x = torch.meshgrid(row * tan_half, col * tan_half * WIDTH / HEIGHT, indexing="ij")
    return torch.stack((x, y, torch.ones_like(x)), dim=-1)


def normalize_disparity(disparity):
    """Remove the per-image affine ambiguity of relative inverse depth."""
    if disparity.ndim != 3 or not torch.isfinite(disparity).all():
        raise ValueError("Expected a finite B×H×W relative inverse-depth tensor")
    field = F.interpolate(disparity.float()[:, None], (GRID_HEIGHT, GRID_WIDTH),
                          mode="bilinear", align_corners=False)[:, 0]
    q = torch.tensor([.1, .5, .9], device=field.device)
    low, middle, high = torch.quantile(field.flatten(1), q, dim=1).unsqueeze(-1).unsqueeze(-1)
    span = high - low
    return torch.where(span > 1e-6, (field - middle) / span.clamp_min(1e-6), 0)


def project_surface(centered):
    """Lift normalized inverse depth onto fixed perspective rays."""
    depth = (1 + DISPARITY_TO_INVERSE_DEPTH * centered).clamp(.4, 1.6).reciprocal()
    points = _rays(centered)[None] * depth[..., None]
    padded = F.pad(points.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate")
    along_x = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
    along_y = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
    normals = F.normalize(torch.cross(along_x, along_y, dim=1), dim=1)
    valid = torch.ones_like(depth, dtype=torch.bool)
    return dict(xyz=points.flatten(1, 2),
                normals=normals.permute(0, 2, 3, 1).flatten(1, 2),
                valid=valid.flatten(1))


def canonical_surface(disparity):
    return project_surface(normalize_disparity(disparity))


def view_consensus(original, reflected):
    """Measure repeatability after bringing the reflected prediction back to the crop."""
    direct = project_surface(original)
    other = project_surface(reflected)
    normal_dot = (direct["normals"] * other["normals"]).sum(-1).clamp(-1, 1)
    angle = torch.acos(normal_dot)
    difference = (original-reflected).abs().flatten(1)
    penalty = difference / VIEW_CHECK["disparity_scale"] + angle / VIEW_CHECK["normal_angle_scale_radians"]
    fused = project_surface((original+reflected) * .5)
    direct.update(fused_xyz=fused["xyz"], fused_normals=fused["normals"],
                  normal_angle=angle, disparity_residual=difference, reliability=torch.exp(-penalty))
    return direct


@torch.inference_mode()
def estimate_points(paths, model_path, device, batch_size=96, *, mirror=False):
    vendor = ROOT / "vendor" / "Depth-Anything-V2-inference"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    from depth_anything_v2.dpt import DepthAnythingV2

    if not paths or batch_size < 1:
        raise ValueError("Depth inference needs images and a positive batch size")
    model_path = Path(model_path)
    if sha256(model_path) != WEIGHT_SHA256:
        raise ValueError("Depth Anything V2 weights differ from the registered Small checkpoint")
    net = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True), strict=True)
    net.to(device).eval()
    cv2.setNumThreads(1)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    output = {}
    tick = time.monotonic()
    next_report = 4000
    for i in range(0, len(paths), batch_size):
        step = paths[i:i+batch_size]
        rgb = np.stack([read_rgb(path) for path in step])
        images = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            batch = (images - mean) / std
            disparity = net(batch)
            if mirror:
                flipped = net(batch.flip((-1,))).flip((-1,))
        field = normalize_disparity(disparity)
        surface = view_consensus(field, normalize_disparity(flipped)) if mirror else project_surface(field)
        if not output:
            output = {key: torch.empty((len(paths), *value.shape[1:]), dtype=value.dtype)
                      for key,value in surface.items()}
        end = i + len(step)
        for key, value in surface.items():
            output[key][i:end].copy_(value)
        if end >= next_report or end == len(paths):
            print(f"Depth Anything V2 {end:,}/{len(paths):,} at {time.monotonic()-tick:.1f}s", flush=True)
            next_report += 4000
    return output
