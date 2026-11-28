"""Verify appearance checkpoints and load ordered features for the model-specific runs."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


JOBS = {
    ("market", "all"): "market-all",
    ("occluded-duke", "all"): "duke-all",
    ("p-duke", "all"): "pduke-all",
}
FINAL_EPOCHS = {"market": 140, "occluded-duke": 100, "p-duke": 100}


def read_json(path):
    return json.loads(path.read_bytes())


def init_evaluation(args):
    from reid3d.appearance import load_appearance
    from reid3d.storage import sha256

    job = JOBS[args.dataset, args.backbone]
    work = args.root / "shared_train" / job
    checkpoint = work / "last.pt"
    receipt = read_json(work / "final_info.json")
    digest = sha256(checkpoint)
    expected = FINAL_EPOCHS[args.dataset]
    if receipt["checkpoint_sha256"] != digest or receipt["epochs"] != expected:
        raise ValueError(f"Expected the completed {expected}-epoch appearance checkpoint in {work}")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    spec, last = state["specification"], state["history"][-1]
    if (spec["job"], spec["dataset"], spec["backbone"], last["epoch"], last["updates"]) != (
            job, args.dataset, args.backbone, receipt["epochs"], receipt["updates"]):
        raise ValueError("Appearance checkpoint and training receipt disagree")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    batch = args.rgb_batch or (320 if args.dataset == "p-duke" else 384)
    model, cfg = load_appearance(state, device, batch_size=batch, workers=args.workers)
    receipt["evaluation"] = {"rgb_batch": batch, "workers": args.workers}
    return device, model, cfg, receipt


def get_rgb(model, cfg, rows, device, *, with_tokens=False):
    from reid3d.appearance import extract_appearance

    result = extract_appearance(model, cfg, rows, device, with_tokens=with_tokens)
    if any(len(value) != len(rows) or value.device.type != "cpu" for value in result.values()):
        raise ValueError("Appearance features do not match the ordered crop list")
    return result


def pduke_inputs(args):
    from dataclasses import replace

    from pduke import metadata, release_rows
    from msmt_data import identity_signature
    from reid3d.storage import sha256

    source = args.time_index
    mapping = read_json(source)["map"]
    qp, gp = release_rows(args.data, "train")
    rows = qp + gp
    cam, frame = metadata(rows, args.data, mapping)
    if not np.all(cam >= 0):
        raise ValueError("Every P-Duke training image must have verified camera and frame metadata")
    recovered = [replace(row, path=f"bounding_box_train/{row.pid:04}_c{c+1}_f{f}.jpg", cam=int(c))
                 for row, c, f in zip(rows, cam, frame, strict=True)]
    return SimpleNamespace(rows=rows, recovered=recovered, mapping=mapping, query_count=len(qp),
                           camera_sha256=sha256(source), train_signature=identity_signature(rows))

