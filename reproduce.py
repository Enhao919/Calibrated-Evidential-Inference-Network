"""Train and evaluate CEI-Net on the six benchmark protocols."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source'
PIPELINE = SOURCE / 'unfreeze100' / 'code'
BASELINE = SOURCE / 'baseline_source' / 'code'
TRAIN_DATASETS = ('market', 'occluded-duke', 'p-duke')
TRANSFER_DATASETS = ('occluded-reid', 'partial-reid')


def parser_for_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train', help='Train or resume the appearance model')
    evaluate = commands.add_parser('evaluate', help='Fit geometry and evaluate the complete model')
    for command in (train, evaluate):
        command.add_argument('--data-root', type=Path, required=True)
        command.add_argument('--work-dir', type=Path, required=True)
        command.add_argument('--gpu', type=int, default=0, help='Physical nvidia-smi GPU index')
        command.add_argument('--workers', type=int, help='Data loader worker count')
        command.add_argument('--batch', type=int, help='Override the reference batch size')
        command.add_argument('--storage-gb', type=int, help='Optional workspace limit in decimal GB')
    train.add_argument('--dataset', choices=(*TRAIN_DATASETS, 'msmt17'), required=True)
    train.add_argument('--parts', type=Path, help='Converted eight-part labels')
    train.add_argument('--solider', type=Path, help='Upstream generic SOLIDER Swin-B checkpoint')
    train.add_argument('--teacher', type=Path, help='Upstream SOLIDER Market-1501 Swin-B teacher')
    train.add_argument('--base-batch', type=int, help='Override the initial training batch size')
    train.add_argument('--adapt-batch', type=int, help='Override the Market adaptation batch size')
    train.add_argument('--through', type=int, help='Pause after this epoch of the final training stage')
    evaluate.add_argument('--dataset', choices=(*TRAIN_DATASETS, *TRANSFER_DATASETS, 'msmt17'), required=True)
    evaluate.add_argument('--depth-weights', type=Path, required=True)
    evaluate.add_argument('--depth-batch', type=int, help='Override the depth inference batch size')
    evaluate.add_argument('--parts', type=Path, help='Converted masks for the MSMT17 training split')
    return parser


def main():
    parser = parser_for_cli()
    args = parser.parse_args()
    if os.name != 'posix':
        parser.error('Run training and evaluation on Linux with NVIDIA CUDA')
    if (args.gpu < 0 or (args.storage_gb is not None and args.storage_gb < 1)
            or (args.workers is not None and args.workers < 0)):
        parser.error('GPU and worker indices must be nonnegative and storage must be positive')
    if args.command == 'train':
        if any(batch is not None and (batch < 8 or batch % 4)
               for batch in (args.batch, args.base_batch, args.adapt_batch)):
            parser.error('Training batches must contain at least two identities with four images each')
        if args.dataset in ('market', 'occluded-duke') and not (args.parts and args.solider):
            parser.error('Market-1501 and Occluded-Duke training require --parts and --solider')
        if args.dataset == 'market' and not args.teacher:
            parser.error('Market-1501 training requires --teacher')
        epochs = {'market': 140, 'occluded-duke': 100, 'p-duke': 100, 'msmt17': 90}[args.dataset]
        if args.through is not None and not 1 <= args.through <= epochs:
            parser.error(f'Use --through between 1 and {epochs} for this dataset')
        args.through = args.through or epochs
    elif any(batch is not None and batch < 1 for batch in (args.batch, args.depth_batch)):
        parser.error('Evaluation batch sizes must be positive')
    if args.dataset == 'msmt17' and (not args.parts or (args.command == 'train' and not args.teacher)):
        parser.error('MSMT17 requires --parts and its training stage also requires --teacher')

    args.data_root = args.data_root.resolve(strict=True)
    args.work_dir = args.work_dir.resolve()
    inputs = (args.data_root,) if args.parts is None else (args.data_root, args.parts.resolve())
    if args.work_dir.is_relative_to(SOURCE) or any(
            args.work_dir.is_relative_to(data) or data.is_relative_to(args.work_dir)
            for data in inputs):
        parser.error('Use independent source, data, labels, and work directories')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(args.gpu),
               PYTHONPATH=os.pathsep.join(map(str, (SOURCE, PIPELINE, BASELINE))),
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', PYTHONHASHSEED='1703',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               REID3D_BASELINE_CODE=str(BASELINE), REID_STORAGE_SCOPE=str(args.work_dir),
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    if args.storage_gb is not None:
        env['REID_STORAGE_BYTES'] = str(args.storage_gb * 1_000_000_000)
    if args.dataset == 'msmt17':
        command = [SOURCE / 'msmt17' / 'msmt_reproduce.py', args.command,
                   '--data', args.data_root, '--work', args.work_dir / 'msmt17',
                   '--labels', args.parts, '--gpu', args.gpu]
        if args.command == 'train':
            command.extend(('--epoch', args.through, '--batch', args.batch or 200, '--teacher', args.teacher,
                            '--market-checkpoint', args.work_dir / 'shared_train' / 'market-all' / 'last.pt'))
        else:
            command.extend(('--epoch', 90, '--geometry', args.depth_weights,
                            '--rgb-batch', args.batch or 384, '--depth-batch', args.depth_batch or 128))
        if args.workers is not None:
            command.extend(('--workers', args.workers))
        subprocess.run([sys.executable, '-B', *map(str, command)], env=env, check=True)
    else:
        os.environ.update(env)
        sys.path[:0] = list(map(str, (SOURCE, PIPELINE, BASELINE)))
        from surface_pipeline import run

        run(args)


if __name__ == '__main__':
    main()
