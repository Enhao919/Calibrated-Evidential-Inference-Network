"""Register training crops whose pseudo-labels cannot supervise body parts."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from inputs import LABELS, PROJECT, partition, read_json, write_json
from occreid.data import cache_path


def scan(row):
    with np.load(cache_path(LABELS / 'train', row.path), allow_pickle=False) as payload:
        if bool(payload['usable']):
            return None
        mask, confidence = payload['label'], payload['confidence']
        verified_ignore = not ((mask != 255) & (confidence > 0)).any()
        status = 'already_ignored' if verified_ignore else 'unusable_foreground'
        return Path(row.path).name, status


def main():
    split = partition()
    data = read_json(PROJECT / 'evidence/data_audit.json')
    with ThreadPoolExecutor(max_workers=4) as pool:
        failed = sorted(item for item in pool.map(scan, split.train) if item is not None)
    result = dict(policy='keep_identity_and_triplet_skip_part_parsing', image_count=len(split.train),
                  split_sha256=split.signature, label_signature=data['label_signature'],
                  counts=dict(Counter(flag for _, flag in failed)), excluded_from_parsing=[name for name, _ in failed])
    write_json(PROJECT / 'evidence' / 'fit_parsing_exclusions.json', result)
    print('MSMT_PARSING_EXCLUSIONS', result['counts'], flush=True)


if __name__ == '__main__':
    main()
