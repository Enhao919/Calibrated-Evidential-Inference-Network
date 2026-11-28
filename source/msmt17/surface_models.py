"""Use the archived complete Depth Anything V2 retrieval branches on MSMT17."""

from types import SimpleNamespace

import numpy as np
import torch

from reid3d import geometry_verify, offset_rank, stable_run
from reid3d.scoring import camera_derangement

from temporal import DATASET


def preload(mode):
    if mode != 'depth-verifier':
        import reid3d.surface_pool_upgrade
    if mode == 'depth-completion':
        import reid3d.surface_completion_upgrade


def fit(mode, recipe, rows, rgb, depth, device, path):
    original_recipe = recipe
    if mode == 'depth-connected':
        original_recipe = recipe['original_recipe']
    elif mode == 'depth-completion':
        original_recipe = recipe['reference_recipe']['original_recipe']
    iterations = recipe.get('iterations', 16)
    a, labels, weights, base, plane, shape, penalty = stable_run._training_data(DATASET, rows, rgb, depth, device)
    variant = original_recipe['variant']
    plane_head = offset_rank.fit(plane, labels, weights, base, iterations, center=True)
    residual = original_recipe['plane_weight'] * offset_rank.correction(plane, plane_head)
    geometry_head = offset_rank.fit(shape[variant], labels, weights, base+residual, iterations)
    original = dict(recipe=original_recipe, camera_penalty=torch.from_numpy(penalty),
                    plane_head=plane_head, geometry_heads={variant: geometry_head}, pair_count=len(a))
    trained = dict(original=original)
    if mode in ('depth-connected', 'depth-completion'):
        from reid3d import surface_pool_upgrade as v3

        ref = recipe if mode == 'depth-connected' else recipe['reference_recipe']
        heads, count, signature, capacity = v3._fit(SimpleNamespace(dataset=DATASET), rows, rgb, depth,
                                                      device, original, ref['iterations'])
        trained['reference'] = dict(recipe=ref, heads=heads, pair_count=count, pair_sha256=signature, capacity=capacity)
    if mode == 'depth-completion':
        from reid3d import surface_completion_upgrade as v4

        trained['completion'] = v4._fit(SimpleNamespace(dataset=DATASET), rows, rgb, depth, original,
                                        device, recipe['iterations'], None)
    return trained, dict(components=list(trained), original_fit_pairs=len(a),
                         reference_fit_pairs=trained.get('reference', {}).get('pair_count'),
                         completion_fit_pairs=trained.get('completion', {}).get('fit_pair_count'),
                         fitted_cadence=trained.get('completion', {}).get('cadence'))


def penalty(state):
    return state['original']['camera_penalty'].numpy()


def score(mode, recipe, state, rgb, depth, native, rows, nq, pairs, arm, device):
    original = state['original']
    original_recipe = original['recipe']
    geometry_variant = original_recipe['variant']
    if mode == 'depth-verifier':
        bank = geometry_verify.make_bank(rgb, depth, device)
        plane, geometric = geometry_verify.pair_features(bank, pairs)
        residual_plane = offset_rank.correction(plane, original['plane_head'])
        residual_shape = offset_rank.correction(geometric[geometry_variant], original['geometry_heads'][geometry_variant])
        correction = original_recipe['plane_weight'] * residual_plane + original_recipe['geometry_weight'] * residual_shape
        return correction, dict(geometry_features=geometry_variant)

    from reid3d import surface_pool_features as pooling
    from reid3d import surface_pool_rank as pool_scorer
    from reid3d import surface_pool_upgrade as v3

    cameras = np.array([r.cam for r in rows])
    donors = camera_derangement(cameras)
    bank, capacity = pooling.build(rgb, depth, device, donors=donors)
    if mode == 'depth-connected':
        measured = pooling.pairs(bank, pairs)
        _, real = v3._shape(rgb, depth, pairs, device)
        _, wrong = v3._shape(rgb, depth, pairs, device, donors=donors)
        fit_state = state['reference']
        predict = pool_scorer.predict(recipe['variant'], fit_state['heads'], measured,
                                      real[geometry_variant], wrong[geometry_variant])
        return pool_scorer.blend(predict, recipe['weights'])['aligned'], dict(pool_capacity_error=capacity)

    from reid3d import surface_completion_features as completion
    from reid3d import surface_completion_rank as scorer
    from reid3d import surface_completion_upgrade as v4

    feature_bank = completion._native(rgb, device)
    fitted = state['completion']
    completed, plans, audit, _limit, _fit = v4._geometry(
        rows, rgb, depth, bank, feature_bank, DATASET, fitted['cadence'], nq,
        fitted['link_threshold'], device, donors=donors)
    if any(np.any(plan['provider'][plan['weight'] > 0] < nq) for plan in plans.values()):
        raise ValueError('A held-out query supplied a temporal part prototype')
    evidence = completion.pair_deltas(bank, feature_bank, completed, pairs, device)
    prior, _, _ = v4._reference(rgb, depth, pairs, bank, donors, original, state['reference'], device)
    measured = scorer.predict(recipe['variant'], evidence, fitted['heads'])
    corrected = scorer.blend(prior, measured, recipe['weight'])
    return corrected['aligned'], dict(**audit, pool_capacity_error=capacity, cadence=fitted['cadence'],
                                     completion_weight=recipe['weight'], link_threshold=fitted['link_threshold'])
