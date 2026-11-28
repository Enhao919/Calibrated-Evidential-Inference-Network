"""Portable hashes and atomic writes for prepared features and research weights."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from contextlib import contextmanager


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else _sha256(handle)


def _sha256(handle):
    h=hashlib.sha256()
    for part in iter(lambda: handle.read(1024*1024),b""):
        h.update(part)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def destination(path, reserve=0):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    stage=path.with_name(path.name+f".tmp.{os.getpid()}")
    project=os.environ.get("REID3D_SERVER_ROOT")
    if project and reserve:
        import fcntl
        with (Path(project)/"runs/.followup_space.lock").open("a+b") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            used=int(subprocess.check_output(["du","-sb","--",project],text=True).split()[0])
            if used + reserve >= 20_000_000_000:
                raise OSError(f"Project has {used} bytes and this write reserves {reserve} bytes")
            yield stage
            stage.replace(path)
    else:
        yield stage
        stage.replace(path)


def save_json(data,path):
    with destination(path) as stage:
        stage.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def save_tensors(data,path,reserve=0):
    import torch
    with destination(path,reserve) as stage:
        torch.save(data,stage)

