"""Resume image-only geometric inference in fixed, ordered shards."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import sys

import torch

from inputs import DATA, MODEL, PROJECT, official, partition, payload_sha, sha256, write_json


MODEL_SOURCE = PROJECT / 'archives' / MODEL.key
FAMILY = MODEL.geometry.split('-', 1)[0]
FAMILIES = {FAMILY: MODEL_SOURCE}
ESTIMATOR = {FAMILY: Path(os.environ.get('REID_MSMT_GEOMETRY', 'geometry-weights')).expanduser().resolve()}
EXPECTED = {
    'depth': '715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378',
}
SHARD = 4096
DEPTH_BATCH = int(os.environ.get('REID_MSMT_DEPTH_BATCH', '128'))


def inventory(phase):
    if phase == 'train':
        return partition().all_train
    query, gallery = official()
    return query + gallery


def geometry_family(variant):
    return 'depth' if variant.geometry.startswith('depth-') else variant.geometry.split('-', 1)[0]


def source(phase, family, rows, sha):
    return dict(dataset='MSMT17_V1', estimator=family, weights_sha256=sha, phase=phase,
                count=len(rows), rows_sha256=payload_sha([Path(row.path).relative_to(DATA).as_posix() for row in rows]))


def directory(family, phase):
    return PROJECT / 'cache' / family / phase


def batch_path(folder, start):
    return folder / f'{start:06d}.pt'


def header_for(root, start, end):
    return dict(**root, start=start, end=end)


@contextmanager
def lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def open_shard(path, expected):
    value = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if value['source'] != expected or any(len(v) != expected['end']-expected['start'] for v in value['features'].values()):
        raise ValueError(f'Invalid ordered geometry cache at {path}')
    return value['features']


def load_bank(family, rows, phase):
    all_rows = inventory(phase)
    idx = {row.path: index for index, row in enumerate(all_rows)}
    requested = torch.tensor([idx[row.path] for row in rows])
    home = directory(family, phase)
    metadata = source(phase, family, all_rows, sha256(ESTIMATOR[family]))
    result = {}
    for start in sorted(set((requested // SHARD * SHARD).tolist())):
        end = min(start + SHARD, len(all_rows))
        values = open_shard(batch_path(home, start), header_for(metadata, start, end))
        positions = torch.nonzero((requested >= start) & (requested < end), as_tuple=False).squeeze(1)
        if not result:
            result = {k: torch.empty((len(rows), *value.shape[1:]), dtype=value.dtype) for k, value in values.items()}
        for key, value in values.items():
            result[key][positions] = value[requested[positions] - start]
    return result


def prepare_bank(family, phase, device):
    from time import monotonic

    if device.type != 'cuda' or torch.cuda.device_count() != 1:
        raise ValueError('Geometry inference requires one of the assigned physical GPUs')
    sys.path.insert(0, str(FAMILIES[family]))
    checkpoint = ESTIMATOR[family]
    sha = sha256(checkpoint)
    if family in EXPECTED and sha != EXPECTED[family]:
        raise ValueError(f'The pinned {family} geometry estimator changed')
    rows = inventory(phase)
    context = source(phase, family, rows, sha)
    home = directory(family, phase)
    with lock(home):
        from reid3d.depth_anything import estimate_points

        for start in range(0, len(rows), SHARD):
            end = min(start + SHARD, len(rows))
            path = batch_path(home, start)
            header = header_for(context, start, end)
            if path.is_file():
                open_shard(path, header)
                continue
            paths = [row.path for row in rows[start:end]]
            tick = monotonic()
            features = estimate_points(paths, checkpoint, device, DEPTH_BATCH, mirror=True)
            pending = path.with_suffix('.pending.pt')
            try:
                torch.save(dict(source=header, features=features), pending)
                os.replace(pending, path)
            finally:
                pending.unlink(missing_ok=True)
            print('MSMT_GEOMETRY_CACHE', family, phase, end, '/', len(rows),
                  f'{monotonic()-tick:.1f}s', flush=True)
        write_json(home / 'complete.json', dict(**context, shard_size=SHARD, provider='cuda',
                                               physical_uuid=os.environ['CUDA_VISIBLE_DEVICES']))


if __name__ == '__main__':
    from inputs import GPU_UUID

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('family', choices=FAMILIES)
    args.add_argument('phase', choices=('train', 'official'))
    options = args.parse_args()
    if not GPU_UUID or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
        raise RuntimeError('Missing physical GPU binding')
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    prepare_bank(options.family, options.phase, torch.device('cuda:0'))
