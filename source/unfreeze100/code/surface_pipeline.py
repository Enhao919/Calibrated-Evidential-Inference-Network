"""Run the supervised stages, then fit the frozen-feature retrieval model."""

from contextlib import contextmanager
import fcntl
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import torch

import experiment
from reid3d.storage import sha256
from repaired_appearance import AUTHOR_SHA256


SOURCE = Path(__file__).resolve().parents[2]
BASE_CONFIG = SOURCE / 'baseline_source/code/configs/portable_baseline.yaml'
RECIPES = SOURCE / 'unfreeze100/archived_v4/surface-v4'
TIME_INDEX = SOURCE.parent / 'configs/pduke_time_index.json'
SOLIDER_SHA256 = 'ba234ac5c271614393d4948430d1cea12aa4d79776e96db5276e529e4a8b74c3'
JOBS = {'market': 'market-all', 'occluded-duke': 'duke-all', 'p-duke': 'pduke-all'}
BASE_EPOCHS = {'market': 60, 'occluded-duke': 40}
BASE_BATCHES = {'market': 96, 'occluded-duke': 256}


@contextmanager
def workspace_lock(work):
    with (work / '.surface.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pretrain(args, parts):
    from occreid.config import load_config, validate_resume
    from occreid.engine import dataset_signature, train
    from occreid.vei_labels import audit_vei_labels
    from reid3d.protocol import read_dataset

    solider = args.solider.resolve(strict=True)
    if sha256(solider) != SOLIDER_SHA256:
        raise ValueError('Expected the generic SOLIDER Swin-B weights listed in the training guide')
    data = read_dataset(args.dataset, args.data_root)
    population = (len(data['train']), data['num_classes'])
    if population != experiment.COUNTS[args.dataset]:
        raise ValueError(f'Unexpected training partition for {args.dataset}: {population}')
    labels = audit_vei_labels(data['train'], parts)
    work = args.work_dir / 'initialization' / args.dataset
    checkpoint = work / 'last.pt'
    cfg = load_config(BASE_CONFIG, dict(data_root=str(args.data_root), pretrained=str(solider),
                                       label_root=str(parts), output_dir=str(work), epochs=200,
                                       eval_period=0, batch_size=args.base_batch or BASE_BATCHES[args.dataset],
                                       test_batch_size=96, workers=6 if args.workers is None else args.workers,
                                       num_classes=data['num_classes'], label_signature=labels['label_signature']))
    if labels['missing'] or labels['usable_fraction'] < cfg['min_label_usable_fraction']:
        raise ValueError('The training part labels do not cover the dataset')
    target = BASE_EPOCHS[args.dataset]
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        validate_resume(state['config'], cfg)
        if state['dataset_signature'] != dataset_signature(data['train']):
            raise ValueError('The saved initialization uses a different training partition')
        complete = state['epoch'] == target
        del state
        if complete:
            return checkpoint
    elif (work / 'run_identity.json').is_file():
        interrupted = Path(mkdtemp(prefix=f'{args.dataset}-interrupted-', dir=work.parent))
        for name in ('run_identity.json', 'config.yaml', 'environment.json', 'steps.jsonl', 'last.pt.tmp'):
            path = work / name
            if path.is_file():
                path.replace(interrupted / name)
    train(cfg, data, torch.device('cuda:0'), resume=checkpoint if checkpoint.is_file() else None, stop_after=target)
    return checkpoint


def train_appearance(args):
    work, dataset = args.work_dir, args.dataset
    parts = args.parts.resolve(strict=True) if args.parts is not None else None
    teacher = args.teacher.resolve(strict=True) if dataset == 'market' else None
    if teacher is not None and sha256(teacher) != AUTHOR_SHA256:
        raise ValueError('Expected the SOLIDER Market-1501 teacher listed in the training guide')
    if dataset == 'p-duke':
        initial = work / 'initialization/market/last.pt'
        if not initial.is_file():
            raise FileNotFoundError('Train Market-1501 in this work directory before training P-Duke')
        state = torch.load(initial, map_location='cpu', weights_only=False, mmap=True)
        if state['epoch'] != BASE_EPOCHS['market'] or state['config']['num_classes'] != 751:
            raise ValueError('P-Duke requires the completed Market-1501 initialization')
        del state
    else:
        initial = pretrain(args, parts)

    workers = (3 if dataset == 'market' else 2) if args.workers is None else args.workers
    options = SimpleNamespace(data=args.data_root, time_index=TIME_INDEX, job=JOBS[dataset],
                              root=work, epochs=100, stop_after_epoch=args.through,
                              batch=args.batch or 192, workers=workers,
                              part_label_root=None, train_part_parsing=False,
                              author_backbone=None, native_consistency=0., checkpoint_period=5)
    if dataset == 'market':
        adaptation = work / 'initialization/market-adaptation'
        adapt = SimpleNamespace(**{**vars(options), 'root': adaptation, 'stop_after_epoch': 100,
                                  'batch': args.adapt_batch or 192,
                                  'workers': 2 if args.workers is None else args.workers})
        experiment.training(adapt, initial)
        initial = adaptation / 'shared_train/market-all/last.pt'
        options.epochs = 140
        options.batch = args.batch or 240
        options.part_label_root = parts
        options.train_part_parsing = True
        options.author_backbone = teacher
        options.native_consistency = 32.0
        options.checkpoint_period = 15
    experiment.training(options, initial)


def evaluate_model(args):
    dataset = args.dataset
    output = args.work_dir / 'results' / dataset
    output.mkdir(parents=True, exist_ok=True)
    workers = (2 if dataset in ('occluded-duke', 'p-duke') else 3) if args.workers is None else args.workers
    params = SimpleNamespace(dataset=dataset, data=args.data_root, root=args.work_dir, output=output,
                             recipes=RECIPES, time_index=TIME_INDEX, device='cuda:0', backbone='all',
                             workers=workers, threads=3, rgb_batch=args.batch,
                             depth_batch=args.depth_batch or 64, depth_weights=args.depth_weights.resolve(strict=True))
    if dataset in JOBS:
        from run_surface_v4 import run
    else:
        from cross_benchmark import run
    run(params)


def run(args):
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select a visible CUDA GPU with --gpu')
    torch.cuda.set_device(0)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('The reference recipe uses a CUDA GPU with native BF16 support')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with workspace_lock(args.work_dir):
        if args.command == 'train':
            train_appearance(args)
        else:
            evaluate_model(args)
