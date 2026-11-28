"""Extract frozen SOLIDER + BPBreID-HR appearance and spatial features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from .bootstrap import baseline_source

if TYPE_CHECKING:
    from occreid.data import Sample


GRID = (16, 8)
TOKEN_DIM = 96
PARTS = 8


def cuda_bf16_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported(including_emulation=False)


def load_appearance(checkpoint, device, batch_size=128, workers=4):
    """Load and freeze a trusted native checkpoint or a compact model/config mapping."""
    if batch_size < 1 or workers < 0:
        raise ValueError("Appearance requires a positive batch size and nonnegative worker count")

    baseline_source()
    from occreid.model import build_model

    state = checkpoint if isinstance(checkpoint, Mapping) else torch.load(
        checkpoint, map_location="cpu", weights_only=False
    )
    if not isinstance(state, Mapping) or not {"model", "config"}.issubset(state):
        raise ValueError("Expected a SOLIDER + BPBreID checkpoint with model and config")
    cfg = dict(state["config"])
    if cfg.get("head_architecture") != "bpbreid" or cfg.get("method") != "vei" or cfg.get("flip_test"):
        raise ValueError("Expected the unflipped eight-part BPBreID appearance checkpoint")
    cfg.update(test_batch_size=batch_size, workers=workers)
    model = build_model(cfg)
    model.load_state_dict(state["model"], strict=True)
    del state
    return model.to(device).eval().requires_grad_(False), cfg


def _projection(width: int, device: torch.device) -> torch.Tensor:
    if width < TOKEN_DIM:
        raise ValueError(f"Token extraction requires feature_dim >= {TOKEN_DIM}")
    generator = torch.Generator(device="cpu").manual_seed(1703)
    matrix = torch.randn((width, TOKEN_DIM), generator=generator, dtype=torch.float32, device="cpu")
    return torch.linalg.qr(matrix, mode="reduced")[0].to(device)


def _inference_dtype(cfg, device: torch.device):
    precision = cfg.get("precision", "bf16")
    if device.type == "cuda":
        if precision == "bf16" and cuda_bf16_supported(device):
            return torch.bfloat16
        if precision == "fp16":
            return torch.float16
    return None


def extract_appearance(model, cfg, rows: Sequence[Sample], device, *, with_tokens=True):
    """Return evaluation embeddings and optional token-grid features in row order on CPU."""
    baseline_source()
    from occreid.engine import make_loader
    from occreid.evaluation import FEATURE_KEYS

    device = torch.device(device)
    width = cfg["feature_dim"]
    grid_size = GRID[0] * GRID[1]
    shapes = {"global": (width,), "foreground": (width,), "parts": (PARTS, width), "visibility": (PARTS,)}
    count = len(rows)
    result = {key: torch.empty((count, *shape), dtype=torch.float32, device="cpu")
              for key, shape in shapes.items()}
    if with_tokens:
        projection = _projection(width, device)
        result["tokens"] = torch.empty((count, grid_size, TOKEN_DIM), dtype=torch.float16, device="cpu")
        result["masks"] = torch.empty((count, PARTS, grid_size), dtype=torch.float16, device="cpu")
    if not count:
        return result

    model.eval()
    dtype = _inference_dtype(cfg, device)
    offset = 0
    with torch.inference_mode():
        for batch in make_loader(rows, cfg):
            images = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                prediction = model(images)

            limit = offset + len(images)
            for key in FEATURE_KEYS:
                evaluation_key = key + "_eval"
                value = prediction[evaluation_key] if evaluation_key in prediction else prediction[key]
                result[key][offset:limit].copy_(value.float())
            if with_tokens:
                with torch.autocast(device.type, enabled=False):
                    spatial = F.adaptive_avg_pool2d(prediction["spatial"].float(), GRID).flatten(2).transpose(1, 2)
                    reduced = model.head.part_reduce(spatial).float()
                    tokens = F.normalize(reduced, dim=-1) @ projection * (reduced.shape[-1] ** 0.5)
                    probabilities = prediction["segmentation"].float().softmax(1)[:, 1:]
                    masks = F.adaptive_avg_pool2d(probabilities, GRID).flatten(2)
                result["tokens"][offset:limit].copy_(tokens)
                result["masks"][offset:limit].copy_(masks)
            offset = limit

    if offset != count:
        raise ValueError(f"Incomplete appearance extraction: received {offset} of {count} rows")
    for key, value in result.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite appearance feature: {key}")
    return result
