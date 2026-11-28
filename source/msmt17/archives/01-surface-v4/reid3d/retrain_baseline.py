"""Retrain the original SOLIDER + BPBreID-HR on Market-1501 or Occluded-Duke."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEVELOPMENT_FRACTION = 0.20
BASELINE_BATCH = {"market": 96, "occluded-duke": 256}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(BASELINE_BATCH), required=True)
    parser.add_argument("--config", type=Path, help="Baseline recipe YAML")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True, help="Original SOLIDER swin_base.pth")
    parser.add_argument("--output", "--output-dir", dest="output", type=Path, required=True)
    parser.add_argument("--device", default="auto", metavar="DEVICE", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"))
    for name in ("batch-size", "instances", "test-batch-size", "workers", "seed", "epochs",
                 "eval-period", "checkpoint-period"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--validation-seed", type=int, default=42)
    parser.add_argument("--stop-after", type=int, default=0,
                        help="Stop at a complete epoch and retain the --epochs scheduler horizon")
    parser.add_argument("--refit", action="store_true", help="Fit all training identities with evaluation disabled")
    parser.add_argument("--resume", nargs="?", const=True, type=Path, metavar="CHECKPOINT",
                        help="Resume from last.pt in --output or the given native training checkpoint")
    parser.add_argument("--probe-steps", type=int, default=0, help="Run a single diagnostic epoch up to this many steps")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.probe_steps < 0 or (args.probe_steps and (args.resume or args.refit)):
        parser.error("--probe-steps requires a positive step count and a fresh development run")
    if args.stop_after < 0:
        parser.error("--stop-after must be nonnegative")

    import torch

    from .appearance import cuda_bf16_supported
    from .bootstrap import baseline_source

    source = baseline_source()
    from occreid.config import load_config
    from occreid.engine import train
    from occreid.vei_labels import audit_vei_labels
    from occreid.vei_validation import internal_identity_split

    from .protocol import read_dataset

    target = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    try:
        device = torch.device(target)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must specify auto, cpu, cuda, or cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count()):
            parser.error(f"CUDA device {device} is unavailable")
        if device.index is not None:
            torch.cuda.set_device(device)

    output = args.output.expanduser().resolve()
    pretrained = args.pretrained.expanduser().resolve()
    resume = output / "last.pt" if args.resume is True else args.resume
    if resume is not None:
        resume = resume.expanduser().resolve()
        if not resume.is_file():
            parser.error(f"Training checkpoint does not exist: {resume}")
    elif not pretrained.is_file():
        parser.error(f"SOLIDER pretrained weights do not exist: {pretrained}")

    overrides = {
        "data_root": str(args.data_root.expanduser().resolve()),
        "label_root": str(args.label_root.expanduser().resolve()),
        "pretrained": str(pretrained),
        "output_dir": str(output),
        "validation_fraction": 0.0 if args.refit else DEVELOPMENT_FRACTION,
        "validation_seed": args.validation_seed,
    }
    if args.config is None:
        overrides.update(batch_size=BASELINE_BATCH[args.dataset], test_batch_size=96, workers=6,
                         epochs=200, eval_period=20)
    for name in ("batch_size", "instances", "test_batch_size", "workers", "seed", "epochs",
                 "eval_period", "checkpoint_period", "precision"):
        value = getattr(args, name)
        if value is not None:
            overrides[name] = value
    if args.refit or args.probe_steps:
        overrides["eval_period"] = 0
    if args.probe_steps:
        overrides["log_interval"] = 1

    config = args.config.expanduser() if args.config else source / "configs" / "portable_baseline.yaml"
    cfg = load_config(config, overrides)
    if cfg.get("method") != "vei" or cfg.get("head_architecture") != "bpbreid":
        parser.error("--config must use the original eight-part BPBreID head")
    if cfg["workers"] < 0 or cfg["test_batch_size"] < 1:
        parser.error("Training requires a nonnegative worker count and a positive test batch size")
    if device.type == "cpu" and cfg["precision"] != "fp32":
        if args.precision is not None:
            parser.error("CPU training requires --precision fp32")
        cfg["precision"] = "fp32"
    if cfg["precision"] == "bf16" and not cuda_bf16_supported(device):
        if args.precision is not None:
            parser.error(f"CUDA device {device} does not support bf16. Select fp16 or fp32.")
        cfg["precision"] = "fp32"

    # The archived Market checkpoints use the default protocol without this key.
    if args.dataset == "occluded-duke":
        cfg["dataset_protocol"] = args.dataset
    data = read_dataset(args.dataset, cfg["data_root"], include_official=False)
    cfg["validation_signature"] = None
    if not args.refit:
        data, split = internal_identity_split(data, cfg["validation_fraction"], cfg["validation_seed"])
        cfg["validation_signature"] = split["signature"]

    audit = audit_vei_labels(data["train"], cfg["label_root"])
    if audit["missing"] or audit["usable_fraction"] < cfg["min_label_usable_fraction"]:
        raise ValueError(f"Training labels failed validation: {audit}")
    cfg["label_signature"] = audit["label_signature"]
    print(json.dumps({
        "dataset": args.dataset,
        "device": str(device),
        "precision": cfg["precision"],
        "train_images": len(data["train"]),
        "train_identities": data["num_classes"],
        "validation_images": len(data["query"]) + len(data["gallery"]),
        "validation_identities": len(data["query"]),
        "validation_signature": cfg["validation_signature"],
        "usable_label_fraction": audit["usable_fraction"],
    }), flush=True)
    return train(cfg, data, device, resume=resume, max_steps=args.probe_steps,
                 stop_after=1 if args.probe_steps else args.stop_after, smoke=bool(args.probe_steps))


if __name__ == "__main__":
    main()
