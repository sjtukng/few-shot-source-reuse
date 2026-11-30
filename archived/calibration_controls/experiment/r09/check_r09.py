"""Preflight numerical and protocol checks without scoring a target query cohort."""

import json
from pathlib import Path

import numpy as np

from calibration_r09 import (fit_reference, paired_budget_effect, policy_grid, posteriors,
                             predict, query_state, support_from)
from evaluate_external import chosen_risk, eval_policies
from gbcf import data_panel
from group_risk import sample_loss
from stratified import unpack
from study_r09 import inputs, paired_draws, summarize


def synthetic(domain, rng, cfg):
    tasks, ways, groups, views = (cfg[key] for key in ('tasks', 'ways', 'groups_per_class', 'views_per_group'))
    supports, queries = ways * groups * views, ways * cfg['queries_per_class']
    return {domain + '_' + name: value for name, value in {
        'support_cos': rng.uniform(-.2, .5, (tasks, supports, groups, ways, views)).astype('f'),
        'support_text': rng.uniform(-.2, .5, (tasks, supports, ways)).astype('f'),
        'query_cos': rng.uniform(-.2, .5, (tasks, queries, groups, ways, views)).astype('f'),
        'query_text': rng.uniform(-.2, .5, (queries, ways)).astype('f'),
        'target': np.repeat(np.arange(ways), cfg['queries_per_class'])}.items()}


def verify_calibration(config):
    cfg = dict(config, tasks=6, queries_per_class=2, bootstrap_draws=200)
    grid = policy_grid(cfg['extra_powers'])
    assert len(np.unique(grid, axis=0)) == 54
    rng = np.random.default_rng(264163)
    reference = dict(synthetic('plant', rng, cfg), **synthetic('dota', rng, cfg))
    bank, legacy = fit_reference(reference, cfg, grid)
    domain = 'chest'
    raw = synthetic(domain, rng, cfg)
    support = support_from(raw, domain, cfg, grid)
    np.testing.assert_array_equal(support['base'], data_panel(raw, domain, cfg)['val_vis'])
    edited = raw[domain + '_support_cos'].copy()
    held_rows = cfg['ways'] * cfg['views_per_group']
    edited[:, :held_rows, 0] = -.95
    altered_support = support_from(dict(raw, chest_support_cos=edited), domain, cfg, grid)
    np.testing.assert_array_equal(support['loss'], altered_support['loss'])
    query = query_state(raw, domain, cfg, support, grid)
    np.testing.assert_array_equal(np.broadcast_to(query['base'].argsort(-1)[:, None], query['probabilities'].shape),
                                  query['probabilities'].argsort(-1))
    rng_perm = rng.permutation(len(query['labels']))
    other = dict(raw, chest_query_cos=raw['chest_query_cos'][:, rng_perm], chest_query_text=raw['chest_query_text'][rng_perm],
                 chest_target=(raw['chest_target'][rng_perm] + 1) % cfg['ways'])
    before = predict(raw, domain, cfg, grid, bank, legacy)
    after = predict(other, domain, cfg, grid, bank, legacy)
    for tag in before['choices']:
        np.testing.assert_array_equal(before['choices'][tag], after['choices'][tag])
    frozen = unpack(raw, domain, cfg)
    original = eval_policies(frozen, [curve.argmin(1) for curve in chosen_risk(frozen, legacy)])
    np.testing.assert_allclose(original, before['outcomes']['v4'], atol=1e-12, rtol=0)
    equal_packets = np.repeat(query['base'][:, :, None], cfg['groups_per_class'], axis=2)
    corrected = paired_budget_effect(dict(query, packets=equal_packets), grid)
    np.testing.assert_allclose(corrected, 0, atol=1e-12, rtol=0)
    direct = [sample_loss(posteriors(np.delete(query['packets'], i, axis=2).mean(2), grid), query['labels'])
              for i in range(cfg['groups_per_class'])]
    reference_delta = query['loss'] - np.mean(direct, 0)
    np.testing.assert_array_equal(paired_budget_effect(query, grid), reference_delta - reference_delta[:, :1])
    print('PASS matched budget-pair sign, identity anchor, full ranking, probability sums, v4 parity, query invariance, and held packet exclusion')

    simulated = paired_draws(before, cfg, cfg['bootstrap_seed'])
    losses, _, draws, _ = simulated
    assert all(np.isfinite(samples).all() and len(samples) == cfg['bootstrap_draws'] for samples in draws.values())
    assert all(abs(losses[name] - sample.mean()) < .04 for name, sample in draws.items())
    copies = [dict(component) for component in simulated]
    for tag in ('paired_residual', 'fold_mixture'):
        copies[0][tag] = copies[0]['v4']
        copies[2][tag] = copies[2]['v4']
    report = summarize('dev', 'b32', {'chest': copies, 'coco': copies}, cfg, cfg['candidate_order'])
    assert report['qualified'] is None
    print('PASS paired draw shapes and zero-gain formal gate rejection')


if __name__ == '__main__':
    cfg = json.loads(Path('config_r09.json').read_text())
    inputs('dev', 'b32', cfg)
    assert not list(Path('.').glob('*/test.npz')) and not Path('dev').exists()
    verify_calibration(cfg)
    print('PASS source and development manifests, encoder hashes, stage roles, and formal feature seal')
