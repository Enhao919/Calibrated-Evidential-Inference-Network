"""Read official MSMT17 V1 manifests and connect the certified pixel labels."""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256 as digest
import json
import os
from pathlib import Path
import sys

from plan import GPU_UUIDS, MODELS


PROJECT = Path(__file__).resolve().parent
NEH = PROJECT
MODEL = next(iter(MODELS.values()))
ROOT = PROJECT / 'runs' / MODEL.key
GPU_UUID = os.environ.get('REID_MSMT_GPU_UUID', '')
DATA = Path(os.environ.get('REID_MSMT_DATA', 'MSMT17_V1')).expanduser().resolve()
LABELS = Path(os.environ.get('REID_MSMT_LABELS', 'converted/MSMT17_V1')).expanduser().resolve()
RUNTIME = PROJECT / 'support'
BASELINE = RUNTIME / 'baseline'
GENERIC = Path(os.environ.get('REID_MSMT_SOLIDER', 'swin_base.pth')).expanduser().resolve()
GENERIC_SHA = 'ba234ac5c271614393d4948430d1cea12aa4d79776e96db5276e529e4a8b74c3'
AUTHOR = Path(os.environ.get('REID_MSMT_TEACHER', 'swin_base_market.pth')).resolve()
BATCH = int(os.environ.get('REID_MSMT_BATCH', '200'))
WORKERS = int(os.environ.get('REID_MSMT_WORKERS', '6'))
DATASETS = ('msmt17',)
PROFILE = MODEL.appearance
INIT = Path(os.environ.get('REID_MSMT_MARKET', 'market_140.pt')).resolve() if PROFILE == 'anchor' else GENERIC
INITIALIZATION = ('repaired_market_140_with_solider_market_teacher_new_msmt_id_heads'
                  if PROFILE == 'anchor' else 'solider_generic_backbone_new_msmt_id_heads')
RECIPE = dict(backbone_lr=1e-5, head_lr=1.6e-4, weight_decay=1e-4, part_weight=.35,
              instances=4, workers=WORKERS, seed=1703, schedule_epochs=100, final_lr_fraction=.15,
              precision='bf16', appearance_profile=PROFILE, anchor_weight=MODEL.anchor_weight,
              empty_part_policy='keep_identity_and_triplet_skip_part_parsing')
if PROFILE == 'erase':
    RECIPE['synchronized_single_erase_probability'] = .5
SOURCE_FILES = (
    BASELINE / 'configs/bpbreid_solider_msf.yaml',
    *(BASELINE / 'occreid' / f'{name}.py' for name in
      ('data', 'model', 'bpbreid_model', 'backbone', 'bpbreid_losses', 'vei_augment', 'vei_labels')),
    RUNTIME / 'msmt_data.py',
    RUNTIME / 'part_supervision.py',
    RUNTIME / 'repaired_appearance.py',
    PROJECT / 'train.py',
    PROJECT / 'inputs.py',
    PROJECT / 'plan.py',
    PROJECT / 'audit_fit_masks.py',
)

sys.path[:0] = [str(PROJECT / 'archives' / MODEL.key), str(BASELINE), str(RUNTIME)]
os.environ['REID3D_BASELINE_CODE'] = str(BASELINE)


def sha256(path):
    value = digest()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f'.{path.name}.{os.getpid()}.pending')
    try:
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def payload_sha(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class Partition:
    dataset: str
    root: Path
    train: list
    query: list
    gallery: list
    all_train: list
    signature: str
    identities: int
    validation_identities: int


@lru_cache
def partition(dataset='msmt17'):
    from msmt_data import fit_order, identity_signature, phase_data, split_training

    if dataset != 'msmt17':
        raise ValueError(dataset)
    source, _ = phase_data(DATA, 'train')
    fit_ids, valid_ids = split_training(source)
    if len(fit_ids) != 833 or len(valid_ids) != 208 or fit_ids & valid_ids:
        raise ValueError('Unexpected MSMT17 training and validation populations')
    labels = {person: i for i, person in enumerate(sorted(fit_ids))}
    train = [replace(row, pid=labels[row.pid]) for row in source if row.pid in fit_ids]
    positions, nq = fit_order(source, valid_ids)
    validation = [source[index] for index in positions]
    if {row.path for row in train} & {row.path for row in validation}:
        raise ValueError('Validation crops overlap the fitted identities')
    if len(validation) + len(train) != len(source):
        raise ValueError('Some of the officially provided training images went unassigned')
    signature = payload_sha([identity_signature(rows) for rows in (train, validation[:nq], validation[nq:])])
    return Partition(dataset, DATA, train, validation[:nq], validation[nq:], source, signature, len(labels), len(valid_ids))


@lru_cache
def official():
    from msmt_data import phase_data

    rows, count = phase_data(DATA, 'test')
    return rows[:count], rows[count:]


class CachedParts:
    def __init__(self, split, image_size):
        from occreid.data import ReIDDataset
        from occreid.vei_labels import validate_manifest

        self.dataset = ReIDDataset(split.train, image_size, training=True, label_root=LABELS / 'train', parts=8)
        self.signature = validate_manifest(LABELS / 'train')['signature']
        path = PROJECT / 'evidence/fit_parsing_exclusions.json'
        policy = read_json(path)
        if (policy['split_sha256'], policy['label_signature'], policy['policy'], policy['image_count']) != (
                split.signature, self.signature, RECIPE['empty_part_policy'], len(split.train)):
            raise ValueError('Parsing exclusion mask does not match the signed fit population')
        excluded = set(policy['excluded_from_parsing'])
        self.skip_parsing = [Path(row.path).name in excluded for row in split.train]
        if sum(self.skip_parsing) != len(excluded):
            raise ValueError('Parsing exclusion list contains an unregistered crop')
        self.parsing_exclusion_count = len(excluded)
        self.parsing_exclusion_sha256 = sha256(path)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        if self.skip_parsing[index]:
            item['label'].fill_(255)
            item['confidence'].zero_()
        return item


@lru_cache
def init_sha():
    if PROFILE != 'anchor':
        actual = sha256(GENERIC)
        if actual != GENERIC_SHA:
            raise ValueError('Expected the generic SOLIDER Swin-B weights')
        return {'solider': actual}
    from repaired_appearance import AUTHOR_SHA256

    receipt = read_json(INIT.with_name('final_info.json'))
    market, teacher = sha256(INIT), sha256(AUTHOR)
    spec = receipt['specification']
    if (receipt['epochs'] != 140 or spec['dataset'] != 'market'
            or spec.get('native_feature_anchor', {}).get('weight') != 32.0
            or receipt['checkpoint_sha256'] != market or teacher != AUTHOR_SHA256):
        raise ValueError('Expected the complete Market-1501 training output and its upstream SOLIDER teacher')
    return {'market': market, 'teacher': teacher}


@lru_cache
def source_sha():
    return payload_sha({path.relative_to(PROJECT).as_posix(): sha256(path) for path in SOURCE_FILES})


def audit(full=False):
    from occreid.data import cache_path
    from occreid.vei_labels import audit_vei_labels, validate_manifest

    split = partition()
    query, gallery = official()
    groups = {'train': split.all_train, 'test': [*query, *gallery]}
    labels = {}
    for group, rows in groups.items():
        root = LABELS / group
        index = validate_manifest(root)
        entries = {item['image']: item for item in index['entries']}
        names = {Path(row.path).name for row in rows}
        if len(entries) != len(rows) or set(entries) != names:
            raise ValueError(f'{group} label manifest diverges from the official image list')
        if any(not cache_path(root, row.path).is_file() for row in rows):
            raise FileNotFoundError(f'MSMT17 V1 {group} has missing part masks')
        labels[group] = dict(count=len(rows), manifest_sha256=index['signature'],
                             eligible=index.get('coverage', {}).get('usable'),
                             parts=index['part_names'], source=index.get('source'))
        if full:
            report = audit_vei_labels(rows, root)
            if report['missing'] or any(count <= 0 for count in report['part_pixels'][1:]):
                raise ValueError(f'{group} failed eight-part mask integrity audit')
            labels[group]['content'] = report
        print('MSMT_LABELS', group, labels[group]['count'], labels[group]['manifest_sha256'], flush=True)
    file_counts = {name: sum(1 for _ in (DATA / f'list_{name}.txt').open()) for name in
                   ('train', 'val', 'query', 'gallery')}
    report = dict(dataset='MSMT17_V1', labels=labels,
                  official_counts=file_counts, manifest_files={name: sha256(DATA / f'list_{name}.txt') for name in file_counts},
                  official_train_identities=1041, official_test_identities=3060,
                  split_sha256=split.signature, split_seed=1703, fit_images=len(split.train), fit_identities=split.identities,
                  validation_identities=split.validation_identities, validation_query=len(split.query),
                  validation_gallery=len(split.gallery), label_signature=labels['train']['manifest_sha256'],
                  fit_camera_counts=dict(Counter(row.cam + 1 for row in split.train)),
                  official_query=len(query), official_gallery=len(gallery), full_label_content_checked=full)
    name = 'label_content_audit.json' if full else 'data_audit.json'
    write_json(PROJECT / 'evidence' / name, report)
    print('MSMT_DATA', json.dumps({k: v for k, v in report.items() if k != 'labels'}), flush=True)


if __name__ == '__main__':
    audit(full='--full' in sys.argv)
