import json
import sys
from pathlib import Path

import numpy as np

from audit_manifest import fingerprint
from evaluate_external import analyze, load, paired_holdouts
from gbcf import data_panel
from group_risk import posteriors, sample_loss


def paired_ci(values, cfg, count):
    tasks, contrasts, queries = values.shape
    ways = cfg['ways']
    assert queries == ways * count
    rng = np.random.default_rng(cfg['bootstrap_seed'] + cfg['groups_per_class'])
    batches = []
    for start in range(0, cfg['bootstrap_draws'], 100):
        size = min(100, cfg['bootstrap_draws'] - start)
        query_ids = (rng.integers(count, size=(size, ways, count))
                     + np.arange(ways)[None, :, None] * count).reshape(size, queries)
        task_ids = rng.integers(tasks, size=(size, tasks))
        weights = np.zeros((size, queries))
        np.add.at(weights, (np.arange(size)[:, None], query_ids), 1 / queries)
        scored = (weights @ values.reshape(tasks * contrasts, queries).T).reshape(size, tasks, contrasts)
        batches.append(scored[np.arange(size)[:, None], task_ids].mean(axis=1))
    limits = np.percentile(np.concatenate(batches), [2.5, 97.5], axis=0).T
    return [dict(point=float(point), ci=bounds.tolist())
            for point, bounds in zip(values.mean((0, 2)), limits)]


def save(path, report):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)


def run(source_path, output):
    source, fit, test = (load(path) for path in (source_path, output / 'target_fit.npz', output / 'test.npz'))
    cfg = json.loads(test['design'].item())
    assert cfg == json.loads(Path('config.json').read_text()) == json.loads(fit['design'].item())
    domain, = list(test['domains'])
    assert list(fit['domains']) == [domain]
    assert [data['stage'].item() for data in (source, fit, test)] == ['fit', 'target_fit', 'test']
    assert source['model'].item() == fit['model'].item() == test['model'].item()
    assert source['weights_sha'].item() == fit['weights_sha'].item() == test['weights_sha'].item()
    assert source['manifest_sha'].item() == fingerprint(Path('reference/fit.json'))
    for stage, data in [('target_fit', fit), ('test', test)]:
        assert data['manifest_sha'].item() == fingerprint(Path(stage + '.json'))

    formal = analyze(source, fit, test, cfg['groups_per_class'])
    base = data_panel(test, domain, cfg)
    raw_ranks = base['query_vis'].argmax(-1)
    assert (posteriors(base['query_vis']).argmax(-1) == raw_ranks[:, None, :]).all()
    held, external = paired_holdouts(test, domain, cfg)
    count = int(test[domain + '_queries_per_class'])
    validation = np.broadcast_to(held[:, None], external.shape)
    components = paired_ci(np.stack([validation, external, validation - external], axis=1), cfg, count)
    assert np.allclose(components[-1]['ci'], formal['pooled_ci'][-1], rtol=0, atol=1e-12)
    brier_at_identity = sample_loss(base['query_vis'], base['query_y'])
    ordinary_index = formal['columns'].index('brier_vs_ordinary_strata')
    report = dict(model=test['model'].item(), weights_sha=test['weights_sha'].item(), formal=formal,
                  test_sha=test['manifest_sha'].item(), target_fit_sha=fit['manifest_sha'].item(),
                  source_sha=source['manifest_sha'].item(),
                  matched=dict(zip(('validation_pp', 'external_pp', 'excess_pp'), components)),
                  identity_brier=float(brier_at_identity.mean()), uniform_brier=1 - 1 / cfg['ways'],
                  exceeds_leakage_gate=components[2]['ci'][0] > cfg['min_excess_pp'],
                  within_external_tolerance=max(map(abs, components[1]['ci'])) <= cfg['external_equivalence_pp'],
                  clear_transfer_degradation=formal['pooled_ci'][ordinary_index][1] < 0)
    save(output / 'results.json', report)
    with (output / 'paired.npz').open('xb') as handle:
        np.savez_compressed(handle, correct=raw_ranks == base['query_y'], held_pp=held, external_pp=external,
                            episode_seeds=test[domain + '_episode_seeds'], labels=base['query_y'],
                            test_sha=test['manifest_sha'], queries_per_class=count)
    print(report['model'], 'leakage/external tolerance/transfer failure:', report['exceeds_leakage_gate'],
          report['within_external_tolerance'], report['clear_transfer_degradation'], flush=True)


def compare(base_path, stronger_path, destination):
    config = json.loads(Path('config.json').read_text())
    base, stronger = (load(path / 'paired.npz') for path in (base_path, stronger_path))
    for key in ('episode_seeds', 'labels', 'test_sha', 'queries_per_class'):
        np.testing.assert_array_equal(base[key], stronger[key])
    top1_gain = (stronger['correct'].astype(float) - base['correct']) * 100
    contrast, = paired_ci(top1_gain[:, None, :], config, int(base['queries_per_class']))
    strength = float(100 * stronger['correct'].mean())
    save(destination, dict(base_top1_pct=float(100 * base['correct'].mean()), stronger_top1_pct=strength,
                           paired_gain_pp=contrast, stronger_gate_passed=strength >= config['strong_top1_pct']
                           and contrast['ci'][0] >= config['strong_gain_pp']))


if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        compare(*(Path(arg) for arg in sys.argv[2:]))
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]))
