"""Train and evaluate the complete model on MSMT17 V1."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


SOURCE = Path(__file__).resolve().parent
ACTIONS = ('train', 'evaluate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=ACTIONS)
    for name in ('data', 'labels', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('geometry', 'market-checkpoint', 'teacher'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--batch', type=int, default=200)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--rgb-batch', type=int, default=384)
    parser.add_argument('--depth-batch', type=int, default=128)
    args = parser.parse_args()
    if os.name != 'posix':
        parser.error('Use Linux or WSL2 with CUDA')
    data, labels = args.data.resolve(strict=True), args.labels.resolve(strict=True)
    work = args.work.resolve()
    if any(work.is_relative_to(path) or path.is_relative_to(work) for path in (SOURCE.parent, data, labels)):
        parser.error('Run files must be outside the source, data, and label directories')
    if (not 1 <= args.epoch <= 90 or args.batch < 8 or args.batch % 4
            or args.workers < 0 or min(args.rgb_batch, args.depth_batch) < 1):
        parser.error('Expected an epoch in 1..90 and a batch of at least two four-image identities')
    if args.action == 'train' and (args.market_checkpoint is None or args.teacher is None):
        parser.error('Training requires the completed Market-1501 model and the SOLIDER Market teacher')
    if args.action == 'evaluate' and args.geometry is None:
        parser.error('Evaluation requires --geometry')
    model = next(iter(json.loads((SOURCE / 'archives.json').read_bytes()).values()))

    import fcntl

    work.mkdir(parents=True, exist_ok=True)
    with (work / '.msmt-release.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        project = work / 'pipeline'
        if not project.exists():
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=work) as scratch:
                staging = Path(scratch) / 'pipeline'
                shutil.copytree(SOURCE, staging, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
                staging.replace(project)
        if (project / 'archives.json').read_bytes() != (SOURCE / 'archives.json').read_bytes():
            raise ValueError('Use a new runtime directory for this model')
        uuid = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=uuid',
                                        '--format=csv,noheader'], text=True).strip()
        if not uuid.startswith('GPU-') or len(uuid.splitlines()) != 1:
            raise ValueError('Select a physical nvidia-smi GPU index')
        vendor = SOURCE.parent / 'vendor/Depth-Anything-V2-inference'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   PYTHONPATH=str(vendor), REID_MSMT_BATCH=str(args.batch), REID_MSMT_GPU_UUID=uuid,
                   REID_MSMT_DATA=str(data), REID_MSMT_LABELS=str(labels), REID_MSMT_WORKERS=str(args.workers),
                   REID_MSMT_RGB_BATCH=str(args.rgb_batch), REID_MSMT_DEPTH_BATCH=str(args.depth_batch),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                   PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', PYTHONHASHSEED='1703',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                   REID_STORAGE_SCOPE=os.environ.get('REID_STORAGE_SCOPE', str(work)))
        for name, asset in (('REID_MSMT_GEOMETRY', args.geometry), ('REID_MSMT_MARKET', args.market_checkpoint),
                            ('REID_MSMT_TEACHER', args.teacher)):
            if asset is not None:
                env[name] = str(asset.resolve(strict=True))

        def run(script, *params):
            subprocess.run([sys.executable, '-B', '-u', str(project / script), *map(str, params)],
                           cwd=project, env=env, check=True)

        if not (project / 'evidence/data_audit.json').is_file():
            run('inputs.py')
        if not (project / 'evidence/fit_parsing_exclusions.json').is_file():
            run('audit_fit_masks.py')
        root = project / 'runs' / model['key']
        if args.action == 'train':
            if not (root / 'configuration.json').exists():
                run('train.py', 'configure')
            run('train.py', 'train', '--through', args.epoch)
            return
        checkpoint = root / 'runs/msmt17/last.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError('Train the MSMT17 model in this work directory before evaluation')
        latest = json.loads(checkpoint.with_name('last.json').read_bytes())
        if latest['epoch'] != args.epoch:
            raise ValueError(f'Finish training through epoch {args.epoch} before evaluation')
        run('geometry_cache.py', 'depth', 'train')
        run('geometry_cache.py', 'depth', 'official')
        run('score.py', 'official', '--epoch', args.epoch, '--checkpoint', checkpoint,
            '--output', root / 'tests' / f'epoch_{args.epoch:03d}')


if __name__ == '__main__':
    main()
