"""Extract registered appearance and Depth Anything V2 surface features."""
import argparse
from pathlib import Path
import time

import torch

from .protocol import DATASETS, phase_rows
from .storage import save_tensors, sha256


TASKS = ("rgb", "surface")
PHASES = ("development", "official")


def make_features(task, rows, index, weights, device, batch_size, workers, *, mirror=False):
    digest = sha256(weights)
    start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(1703)
    if task == "rgb":
        from .appearance import extract_appearance, load_appearance

        net, cfg = load_appearance(weights, device, batch_size, workers)
        if cfg.get("validation_signature") != index["split_signature"]:
            raise ValueError("Use the native weights matching the original fitting identities")
        if cfg.get("flip_test") or cfg.get("retrieval_rule") != "bpbreid":
            raise ValueError("The registered native inference recipe is required")
        features = extract_appearance(net, cfg, rows, device, with_tokens=True)
    elif task == "surface":
        from .depth_anything import SOURCE, VIEW_CHECK, estimate_points

        features = estimate_points([r.path for r in rows], weights, device, batch_size, mirror=mirror)
    else:
        raise ValueError(task)
    if any(len(v) != len(rows) or v.device.type != "cpu" for v in features.values()):
        raise ValueError("Feature count or placement differs from the registered crop order")
    payload = dict(index=index, weights_sha256=digest, task=task, features=features,
                   seconds=time.monotonic()-start, torch_version=str(torch.__version__),
                   device=str(device), peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
    if task == "surface":
        payload["geometry_source"] = SOURCE
        if mirror:
            payload["view_check"] = VIEW_CHECK
    print(f"{index['dataset']} {index['phase']} {task} {len(rows):,} rows in {payload['seconds']:.1f}s", flush=True)
    return payload


def validate_cache(payload, index, task, weights_digest=None):
    from .depth_anything import SOURCE

    if payload["index"] != index or payload["task"] != task:
        raise ValueError(f"The {task} cache differs from the requested phase or crop order")
    if weights_digest and payload["weights_sha256"] != weights_digest:
        raise ValueError(f"The {task} cache uses an unregistered checkpoint")
    features = payload["features"]
    if any(len(v) != index["fit"] + index["query"] + index["gallery"] for v in features.values()):
        raise ValueError(f"Incomplete {task} feature cache")
    if task == "rgb" and ("tokens" not in features or "masks" not in features):
        raise ValueError("RGB cache requires the spatial tokens and part probabilities")
    if task == "surface" and (payload.get("geometry_source") != SOURCE or
                               payload["weights_sha256"] != SOURCE["weights_sha256"]):
        raise ValueError("Use the surface estimated by the new pinned depth and projection recipe")
    return payload


def read_cache(path, index, task, weights_digest=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    result = validate_cache(payload, index, task, weights_digest)
    print(f"Verified {task} cache {path}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mirror", action="store_true", help="Register reflected-depth consistency features")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Require a positive batch size and nonnegative worker count")
    rows, index = phase_rows(args.dataset, args.data_root, args.phase)
    output = args.output / f"{args.task}.pt"
    if output.is_file():
        read_cache(output, index, args.task, sha256(args.weights))
        return
    name = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(name)
    torch.set_num_threads(max(1, min(args.workers, 8)))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    result = make_features(args.task, rows, index, args.weights, device, args.batch_size, args.workers,
                           mirror=args.mirror)
    size = sum(v.numel()*v.element_size() for v in result["features"].values())
    save_tensors(result, output, size+8_000_000)


if __name__ == "__main__":
    main()
