"""P-Duke split, camera metadata, and retrieval protocol."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch


def rows_in(directory, count):
    from occreid.data import Sample

    files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".tif", ".png"})
    if len(files) != count:
        raise ValueError(f"Unexpected image count under {directory}: {len(files)}")
    rows = []
    for i, path in enumerate(files):
        pid = int(path.name.split("_", 1)[0])
        if path.parent.name.isdigit() and int(path.parent.name) != pid:
            raise ValueError(f"The release's filename and folder encode different identities: {path}")
        rows.append(Sample(str(path), pid, -1, i))
    return rows


def measure(scores, query, gallery):
    qid = torch.tensor([row.pid for row in query])
    gid = torch.tensor([row.pid for row in gallery])
    order = torch.argsort(torch.from_numpy(scores), dim=1, stable=True)
    hits = gid[order] == qid[:, None]
    possible = hits.sum(1)
    if not bool(torch.all(possible > 0)):
        raise ValueError("A published probe has no positive in the official gallery")
    rank = torch.arange(1, len(gallery) + 1, dtype=torch.float64)
    ap = (hits * (hits.cumsum(1) / rank)).sum(1) / possible
    return dict(rank1=float(hits[:, 0].double().mean()), mAP=float(ap.mean()),
                correct=int(hits[:, 0].sum()), valid_queries=len(query))


def release_rows(root, phase):
    counts = (2647, 10280) if phase == "train" else (2163, 9053)
    fields = ("occluded_body_images", "whole_body_images")
    return [rows_in(root / phase / typ, count) for typ, count in zip(fields, counts, strict=True)]


def metadata(rows, root, mapping):
    hits = [mapping.get(Path(row.path).relative_to(root).as_posix(), (-1, -1)) for row in rows]
    cam, frame = np.asarray(hits, dtype=np.int32).T
    return cam, frame


def arm_inputs(native, nq, cam, frame, penalty):
    from reid3d import ranking
    from reid3d.camera_prior import signed_bins

    timed = np.empty_like(native)
    recognized = cam >= 0
    safe = cam.clip(0)
    for start in range(0, len(cam), 192):
        sl = slice(start, start + 192)
        ok = recognized[sl, None] & recognized[None, :]
        bins = signed_bins(frame[None, :] - frame[sl, None])
        cost = penalty[safe[sl, None], safe[None, :], bins]
        timed[sl] = native[sl] + ranking.TIME_STRENGTH * np.where(ok, cost, 0)
    np.fill_diagonal(timed, 0)
    arms = {}
    for name, square in (("image", native), ("time", timed)):
        raw, rr = square[:nq, nq:].copy(), ranking.reranked_rows(square, nq)
        selected = ranking.candidate_indices(raw, rr, cam)
        arms[name] = dict(raw=raw, reranked=rr, selected=selected, peak=square[:, :nq].max(0))
    all_codes = np.union1d(arms["image"]["selected"], arms["time"]["selected"])
    ng = len(cam) - nq
    pairs = np.column_stack((all_codes // ng, all_codes % ng + nq))
    for arm in arms.values():
        arm["projection"] = np.searchsorted(all_codes, arm["selected"])
    return arms, pairs


def training_split(data, time_index):
    query, gallery = release_rows(data, "train")
    rows = query + gallery
    cameras, _ = metadata(rows, data, json.loads(time_index.read_bytes())["map"])
    identities = {pid: index for index, pid in enumerate(sorted({row.pid for row in rows}))}
    if len(identities) != 665 or (cameras < 0).any():
        raise ValueError("P-Duke training rows do not match the camera/frame index")
    return [replace(row, pid=identities[row.pid], cam=int(cameras[i]), source=i)
            for i, row in enumerate(rows)], len(identities)
