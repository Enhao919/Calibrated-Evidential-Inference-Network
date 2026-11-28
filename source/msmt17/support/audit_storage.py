"""Serialize writes within the workspace and check available disk space."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from shutil import disk_usage
import subprocess

import torch


def payload_size(value):
    if isinstance(value, torch.Tensor):
        return value.untyped_storage().nbytes()
    if isinstance(value, dict):
        return sum(payload_size(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(payload_size(item) for item in value)
    return 0


@contextmanager
def space_for(owner_root, predicted_bytes):
    owner_root = Path(owner_root)
    root = Path(os.environ.get("REID_STORAGE_SCOPE", str(owner_root.parent))).resolve(strict=True)
    if not owner_root.resolve().is_relative_to(root):
        raise ValueError(f"Experiment directory is outside the storage scope: {owner_root}")
    limit = os.environ.get("REID_STORAGE_BYTES")
    with (root / ".reid_storage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # The reservation covers the entire new file while the old one exists.
        free = disk_usage(root).free
        if predicted_bytes > free:
            raise OSError(f"Checkpoint or cache needs {predicted_bytes} bytes, with {free} bytes free in {root}")
        if limit is not None:
            used = int(subprocess.check_output(["du", "-sx", "-B1", str(root)], text=True).split()[0])
            if used + predicted_bytes > int(limit):
                raise OSError(f"Workspace limit exceeded: {used} + {predicted_bytes} > {limit} bytes")
        yield


def save_under_budget(path, payload, owner_root):
    path = Path(path)
    pending = path.with_suffix(".partial")
    estimate = payload_size(payload) + 16 * 1024**2
    with space_for(owner_root, estimate):
        try:
            torch.save(payload, pending)
            if pending.stat().st_size > estimate:
                raise OSError("Unexpected checkpoint size")
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)
