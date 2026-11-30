"""Evaluate the frozen target-only grouped-risk method against R08 v4."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_manifest import fingerprint
from evaluate_external import eval_policies, load
from stratified import learn_profiles, transfer, unpack


def paired_statistics(local_brier, v4_brier, local_curve, v4_curve, reference, cfg):
    query_count = reference.shape[-1]
    ways, per_class = cfg['ways'], cfg['queries_per_class']
    tasks, policies = reference.shape[:2]
    draws = cfg['bootstrap_draws']
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    chunks = []

    for start in range(0, draws, 100):
        batch = min(100, draws - start)
        query_ids = (rng.integers(per_class, size=(batch, ways, per_class))
                     + np.arange(ways)[None, :, None] * per_class).reshape(batch, query_count)
        task_ids = rng.integers(tasks, size=(batch, tasks))
        weights = np.zeros((batch, query_count))
        np.add.at(weights, (np.arange(batch)[:, None], query_ids), 1 / query_count)

        sampled_local_brier = (weights @ local_brier.T).reshape(batch, tasks)
        sampled_v4_brier = (weights @ v4_brier.T).reshape(batch, tasks)
        sampled_local_brier = sampled_local_brier[np.arange(batch)[:, None], task_ids].mean(axis=1)
        sampled_v4_brier = sampled_v4_brier[np.arange(batch)[:, None], task_ids].mean(axis=1)

        sampled_truth = (weights @ reference.reshape(tasks * policies, query_count).T)
        sampled_truth = sampled_truth.reshape(batch, tasks, policies)
        sampled_truth = sampled_truth[np.arange(batch)[:, None], task_ids]
        sampled_local_curve = np.abs(local_curve[task_ids] - sampled_truth).mean(axis=(1, 2))
        sampled_v4_curve = np.abs(v4_curve[task_ids] - sampled_truth).mean(axis=(1, 2))
        curve_gain = sampled_v4_curve - sampled_local_curve
        relative_gain = curve_gain / np.maximum(sampled_v4_curve, 1e-12)
        chunks.append(np.column_stack((sampled_v4_brier - sampled_local_brier, curve_gain, relative_gain)))

    boot = np.concatenate(chunks)
    v4_mae = np.abs(v4_curve - reference.mean(-1)).mean()
    local_mae = np.abs(local_curve - reference.mean(-1)).mean()
    point = np.asarray([v4_brier.mean() - local_brier.mean(), v4_mae - local_mae,
                        (v4_mae - local_mae) / max(v4_mae, 1e-12)])
    limits = np.percentile(boot, [2.5, 97.5], axis=0).T
    names = ('brier_v4_minus_local', 'curve_mae_v4_minus_local', 'curve_mae_relative_gain')
    return {name: {'point': float(value), 'ci': interval.tolist()}
            for name, value, interval in zip(names, point, limits)}, v4_mae, local_mae


def run(root, stage, destination):
    assert stage in ('target_fit', 'test')
    method = Path(__file__).resolve().parent
    cfg_method = json.loads((method / 'config_final.json').read_text())
    if stage == 'test':
        receipt = json.loads((method / 'formal_authorization_final.json').read_text())
        assert receipt['method_sha256'] == fingerprint(Path(__file__))
        assert receipt['test_manifest_sha256'] == fingerprint(root / 'test.json')
        assert receipt['development_result_sha256'] == fingerprint(method / 'target_fit.local_gate.json')

    config = json.loads((root / 'config.json').read_text())
    raw = load(root / 'b32' / (stage + '.npz'))
    manifest = root / (stage + '.json')
    manifest_sha = fingerprint(manifest)
    assert raw['stage'].item() == stage and raw['model'].item() == cfg_method['model']
    assert raw['manifest_sha'].item() == manifest_sha
    assert json.loads(raw['design'].item()) == config
    assert config['bootstrap_draws'] == cfg_method['bootstrap_draws']

    target = unpack(raw, cfg_method['domain'], config)
    source_raw = load(root / 'reference' / 'source_b32.npz')
    source_cfg = json.loads(source_raw['config'].item())
    assert source_raw['model'].item() == cfg_method['model'] and source_raw['stage'].item() == 'fit'
    source = {name: unpack(source_raw, name, source_cfg) for name in ('plant', 'dota')}
    references = learn_profiles(source)
    local_curves = [part['fold_rel'] for part in target['parts']]
    v4_curves = [transfer(part, reference) for part, reference in zip(target['parts'], references)]
    local_policy = [curve.argmin(axis=1) for curve in local_curves]
    v4_policy = [curve.argmin(axis=1) for curve in v4_curves]
    local_brier = eval_policies(target, local_policy)
    v4_brier = eval_policies(target, v4_policy)
    tasks = np.arange(len(target['hits']))

    for selected in (local_policy, v4_policy):
        correct = sum(part['test_mask'] & target['hits'][tasks, index]
                      for part, index in zip(target['parts'], selected))
        np.testing.assert_array_equal(correct, target['hits'][:, 0, :])

    local_diagonal = sum(part['fit_weight'][:, None] * curve
                         for part, curve in zip(target['parts'], local_curves))
    v4_diagonal = sum(part['fit_weight'][:, None] * curve
                      for part, curve in zip(target['parts'], v4_curves))
    statistics, v4_mae, local_mae = paired_statistics(
        local_brier, v4_brier, local_diagonal, v4_diagonal, target['ref'],
        dict(config, bootstrap_seed=cfg_method['bootstrap_seed'], bootstrap_draws=cfg_method['bootstrap_draws']),
    )
    brier_pass = (statistics['brier_v4_minus_local']['point'] >= cfg_method['min_brier_gain']
                  and statistics['brier_v4_minus_local']['ci'][0] > 0)
    curve_pass = (statistics['curve_mae_relative_gain']['point'] >= cfg_method['min_curve_relative_gain']
                  and statistics['curve_mae_v4_minus_local']['ci'][0] > 0)
    report = {
        'stage': stage,
        'method': cfg_method['method'],
        'model': cfg_method['model'],
        'manifest_sha256': manifest_sha,
        'source_manifest_sha256': source_raw['manifest_sha'].item(),
        'development_result_sha256': fingerprint(method / 'target_fit.local_gate.json') if stage == 'test' else None,
        'classes': raw['chest_classes'].tolist(),
        'tasks': int(len(raw['chest_episode_seeds'])),
        'query_patients': int(len(raw['chest_target'])),
        'bootstrap_seed': cfg_method['bootstrap_seed'],
        'bootstrap_draws': cfg_method['bootstrap_draws'],
        'top1_pct': float(100 * target['hits'][:, 0, :].mean()),
        'top1_identical': True,
        'brier': {'local_only': float(local_brier.mean()), 'v4_fixed_transfer': float(v4_brier.mean())},
        'risk_curve_mae': {'local_only': local_mae, 'v4_fixed_transfer': v4_mae},
        'statistics': statistics,
        'gate': {'brier': bool(brier_pass), 'curve': bool(curve_pass), 'passed': bool(brier_pass and curve_pass)},
    }
    with Path(destination).open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    with Path(destination).with_suffix('.npz').open('xb') as handle:
        np.savez_compressed(handle, local_brier_by_query=local_brier, v4_brier_by_query=v4_brier,
                            local_curve=local_diagonal, v4_curve=v4_diagonal, query_relative_risk=target['ref'],
                            local_policy=np.stack(local_policy), v4_policy=np.stack(v4_policy))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    stage = sys.argv[2]
    destination = Path(sys.argv[3]).resolve()
    run(root, stage, destination)
