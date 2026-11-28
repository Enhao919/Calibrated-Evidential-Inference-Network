"""Validate or formally evaluate one signed full MSMT17 V1 checkpoint."""

import argparse
from dataclasses import replace
import gc
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from geometry_cache import ESTIMATOR, geometry_family, load_bank
from gpu_ranking import Ranking, assess, correct
from inputs import DATA, GPU_UUID, MODEL, PROJECT, ROOT, WORKERS, official, partition, read_json, sha256, write_json
from plan import GPU_UUIDS
from temporal import DATASET, adapt_archived_modules


def bootstrap_registry():
    record = read_json(PROJECT / 'archives.json')[MODEL.key]
    capsule = PROJECT / 'archives' / MODEL.key
    files = {path.name: sha256(path) for path in (capsule / 'reid3d').glob('*.py')}
    if files != record['files']:
        raise ValueError('The scoring source diverges from the original read-only archive')
    sys.path.insert(0, str(capsule))
    return record


def extract(model, cfg, rows, device, with_tokens):
    from reid3d.appearance import extract_appearance

    requested = int(os.environ.get('REID_MSMT_RGB_BATCH', '384'))
    batches = [requested]
    batches.extend(batch for batch in (384, 320, 256, 192, 128, 64, 32, 16) if batch < requested)
    for batch in batches:
        try:
            torch.cuda.reset_peak_memory_stats(device)
            values = extract_appearance(model, dict(cfg, test_batch_size=batch, workers=WORKERS),
                                        rows, device, with_tokens=with_tokens)
            peak = torch.cuda.max_memory_reserved(device) / 1024**3
            print('MSMT_APPEARANCE', len(rows), batch, round(peak, 2), flush=True)
            return values, batch, peak
        except torch.cuda.OutOfMemoryError:
            print('MSMT_FEATURE_BATCH_OOM', len(rows), batch, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    raise RuntimeError('Archived appearance extraction failed at all available GPU batches')


def fit_aliases(split):
    # Historical fit kernels require a bounding_box_train basename. Use these
    # aliases only after feature extraction, under the signed train-only split.
    return [replace(row, path=str(DATA / 'bounding_box_train' / Path(row.path).name)) for row in split.train]


def run(phase, epoch, checkpoint, destination, device):
    record = bootstrap_registry()
    variant = record['geometry']
    family = geometry_family(MODEL)
    import surface_models as backend

    backend.preload(variant)
    from reid3d import ranking
    from reid3d.appearance import load_appearance

    data = read_json(PROJECT / 'evidence/data_audit.json')
    configuration = ROOT / 'configuration.json'
    exclusions_path = PROJECT / 'evidence/fit_parsing_exclusions.json'
    excluded = read_json(exclusions_path)
    archive_digest = sha256(PROJECT / 'archives.json')
    checkpoint_hash = sha256(checkpoint)
    split = partition()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    spec = state['specification']
    if (spec['config_sha256'], state['history'][-1]['epoch'], spec['label_signature'],
        spec['train_pixel_classifier'], spec['experiment'], spec['backbone']) != (
            sha256(configuration), epoch, data['label_signature'], True, MODEL.key, 'all'):
        raise ValueError('The evaluated checkpoint does not satisfy full MSMT17 identity and part supervision')
    if not state['history'][0].get('first_update') or state['history'][-1]['supervised_foreground_pixels'] <= 0:
        raise ValueError('No proven identity or eight-part supervision update in the weights')
    if (spec.get('parsing_exclusion_sha256'), spec.get('parsing_exclusion_count')) != (
            sha256(exclusions_path), len(excluded['excluded_from_parsing'])):
        raise ValueError('Checkpoint does not use the audited no-foreground label policy')
    model, cfg = load_appearance(state, device)
    del state
    recipe = record['recipe']
    fit_spec = dict(model=MODEL.key, epoch=epoch, checkpoint_sha256=checkpoint_hash,
                    archive_registry_sha256=archive_digest, geometry_weights_sha256=sha256(ESTIMATOR[family]),
                    split_sha256=split.signature, fit_identities=split.identities, fit_images=len(split.train),
                    recipe=recipe)
    node = f'epoch_{epoch:03d}'
    validation = ROOT / 'validation' / node
    expected_destination = (ROOT / 'tests' / node) if phase == 'official' else validation
    if destination.resolve() != expected_destination.resolve():
        raise ValueError(f'Unexpected output path for this {phase} scoring node: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    bank_path = destination / 'fitted_geometry.pt'
    prior_bank = validation / 'fitted_geometry.pt'
    if phase == 'official' and not bank_path.is_file() and prior_bank.is_file():
        prior = torch.load(prior_bank, map_location='cpu', weights_only=True)
        if prior['source'] == fit_spec:
            os.link(prior_bank, bank_path)
        del prior
    result_path = destination / 'score.json'
    if result_path.is_file():
        old = read_json(result_path)
        if old['fit_spec'] != fit_spec or old['phase'] != phase or old['geometry_sha256'] != sha256(bank_path):
            raise ValueError('Existing score is for a different appearance or geometry')
        return
    scratch = ROOT / 'scratch'
    scratch.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    with Ranking(device, scratch) as compute, adapt_archived_modules(
            ranking=ranking, graph=compute.make_graph_inputs, timed=compute.add_time,
            appearance_distance=compute.appearance_distance):
        if bank_path.is_file():
            packet = torch.load(bank_path, map_location='cpu', weights_only=True)
            if packet['source'] != fit_spec:
                raise ValueError('Existing geometry was fitted on different evidence')
            trained, fit_audit = packet['state'], packet['audit']
        else:
            print('MSMT_FULL_FIT', MODEL.key, epoch, variant, flush=True)
            rgb, batch, peak = extract(model, cfg, split.train, device, True)
            geometry = load_bank(family, split.train, 'train')
            torch.cuda.empty_cache()
            trained, fit_audit = backend.fit(variant, recipe, fit_aliases(split), rgb, geometry,
                                              device, destination / 'geometry')
            fit_audit.update(appearance_batch=batch, appearance_peak_gib=peak)
            del rgb, geometry
            pending = bank_path.with_suffix('.pending.pt')
            torch.save(dict(source=fit_spec, state=trained, audit=fit_audit), pending)
            os.replace(pending, bank_path)

        query, gallery = official() if phase == 'official' else (split.query, split.gallery)
        nquery, rows = len(query), [*query, *gallery]
        rgb, batch, peak = extract(model, cfg, rows, device, True)
        del model
        torch.cuda.empty_cache()
        geometry = load_bank(family, rows, 'train' if phase == 'validation' else phase)
        native = compute.appearance_distance(rgb, device)
        arms, pairs = compute.make_graph_inputs(native, rows, DATASET, backend.penalty(trained), nquery)
        arm = arms['time']
        correction, diagnostics = backend.score(variant, recipe, trained, rgb, geometry, native, rows, nquery,
                                                pairs, arm, device)
        if correction.shape != (len(pairs),) or not np.isfinite(correction).all():
            raise ValueError('The archived geometry branch produced invalid corrections')
        nonzero = int(np.count_nonzero(correction[arm['projection']]))
        raw, reranked = correct(arm, correction)
        stats = dict(raw=assess(raw, rows, nquery, device), reranked=assess(reranked, rows, nquery, device))
        if any(result['valid_queries'] + result['skipped_queries'] != nquery for result in stats.values()):
            raise ValueError('An evaluation score skipped unaccounted queries')
    recovery_file = checkpoint.parent / 'reconstruction.json'
    recovery = read_json(recovery_file) if recovery_file.is_file() else None
    values = dict(**stats, epoch=epoch, model=MODEL.key, phase=phase, geometry=variant, fit_spec=fit_spec,
                  appearance_batch=batch, appearance_peak_gib=peak, physical_uuid=GPU_UUID,
                  geometry_sha256=sha256(bank_path), geometry_fit=fit_audit,
                  evidence=dict(**diagnostics, nonzero_scored_corrections=nonzero, candidates=len(pairs)),
                  baseline='SOLIDER Swin-B + BPBreID-HR', query=len(query), gallery=len(gallery),
                  checkpoint_reconstruction=recovery,
                  seconds=time.monotonic()-begin)
    write_json(result_path, values)
    print('MSMT_FULL_SCORE', MODEL.key, phase, epoch, json_dumps(stats), flush=True)


def json_dumps(value):
    import json

    return json.dumps(value, allow_nan=False)


def device_setup():
    if (GPU_UUID not in GPU_UUIDS.values() or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID
            or torch.cuda.device_count() != 1):
        raise RuntimeError('MSMT17 scoring requires the assigned physical GPU 0 or 1')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid).removeprefix('GPU-') != GPU_UUID.removeprefix('GPU-'):
        raise ValueError('CUDA mapped the score process to an unexpected physical GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    return device


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('validation', 'official'))
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.phase, args.epoch, args.checkpoint, args.output, device_setup())
