"""Evaluate the preregistered adaptive risk-mixture method on an R08 panel."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_manifest import fingerprint
from evaluate_external import eval_policies, load
from gbcf import data_panel, normalized_exp
from group_risk import DESCRIPTORS, POLICIES, posteriors, sample_loss
from stratified import learn_profiles, transfer, unpack


def adaptive_curves(raw, panel, references, cfg):
    """Blend support-only group risk with the frozen weighted source estimate."""
    base = data_panel(raw, 'chest', cfg)
    prediction = base['val_vis']
    support = raw['chest_support_cos'].astype(float)
    groups, ways, views = (cfg[key] for key in ('groups_per_class', 'ways', 'views_per_group'))
    labels = base['val_y']
    losses = sample_loss(posteriors(prediction), labels)
    text_losses = sample_loss(base['val_text'], labels)
    rows_per_group = ways * views
    rows = np.arange(groups * rows_per_group).reshape(groups, ways, views)
    held_spread = []

    for held, image_rows in enumerate(rows):
        selected = slice(held * rows_per_group, (held + 1) * rows_per_group)
        other_groups = np.arange(groups) != held
        held_spread.append(source_spread(support[:, selected][:, :, other_groups], prediction[:, selected]))

    held_spread = np.concatenate(held_spread, axis=1)
    strata = held_spread > np.median(held_spread, axis=1, keepdims=True)
    group_risks = []
    parts = []

    for stratum in range(2):
        mask = strata == bool(stratum)
        group_curve = []
        for group, image_rows in enumerate(rows):
            indices = image_rows.reshape(-1)
            selected_mask = mask[:, indices]
            risk = conditional(losses[:, :, indices], selected_mask)
            text = conditional(text_losses[:, None, indices], selected_mask)
            group_curve.append(risk - text)
        group_risks.append(np.stack(group_curve, axis=1))
        parts.append(panel['parts'][stratum])

    output = []
    for part, reference, local_groups in zip(parts, references, group_risks):
        features, source_risks, scale = reference
        difference = (part['profile'][:, None] - features[None]) / scale
        distance = difference[:, :, 0] ** 2 / 0.4**2 + (difference[:, :, 1:] ** 2).mean(-1) / 0.5**2
        weights = normalized_exp(-distance / 2)
        source = weights @ source_risks
        local = part['fold_rel']
        local_weight, effective_count, local_uncertainty, source_uncertainty, discrepancy = reliability_weight(
            local, local_groups, source, source_risks, weights, groups,
            cfg['local_weight_minimum'], cfg['zero_tolerance'],
        )

        output.append({
            'adaptive': local_weight[:, None] * local + (1 - local_weight[:, None]) * source,
            'v4': cfg['baseline_local_weight'] * local + (1 - cfg['baseline_local_weight']) * source,
            'local': local,
            'source': source,
            'half': 0.5 * local + 0.5 * source,
            'local_weight': local_weight,
            'source_ess': effective_count,
            'local_uncertainty': local_uncertainty,
            'source_uncertainty': source_uncertainty,
            'discrepancy': discrepancy,
        })
    return output


def reliability_weight(local, local_groups, source, source_risks, source_weights,
                       groups, minimum, tolerance):
    source_variance = np.sum(
        source_weights[:, :, None] * (source_risks[None] - source[:, None]) ** 2,
        axis=1,
    )
    effective_count = 1 / np.sum(source_weights**2, axis=1)
    source_uncertainty = (source_variance[:, DESCRIPTORS] / effective_count[:, None]).mean(-1)
    local_uncertainty = (local_groups.var(axis=1, ddof=1)[:, DESCRIPTORS] / groups).mean(-1)
    discrepancy = ((local[:, DESCRIPTORS] - source[:, DESCRIPTORS])**2).mean(-1)
    denominator = local_uncertainty + source_uncertainty + discrepancy
    local_weight = np.full(len(local), minimum)
    valid = denominator > tolerance
    local_weight[valid] = np.maximum(
        minimum,
        (source_uncertainty[valid] + discrepancy[valid]) / denominator[valid],
    )
    return local_weight, effective_count, local_uncertainty, source_uncertainty, discrepancy


def source_spread(cosines, prediction):
    labels = prediction.argmax(-1)
    relevant = np.take_along_axis(cosines, labels[:, :, None, None, None], axis=-2)[..., 0, :]
    return relevant.max(-1).std(-1)


def conditional(loss, mask):
    return ((loss * mask[:, None]).sum(-1) + 0.1 * loss.mean(-1)) / (mask[:, None].sum(-1) + 0.1)


def bootstrap_differences(estimates, evaluation, reference, cfg):
    methods = ('v4', 'local', 'source', 'half', 'adaptive')
    brier = {name: evaluation[name] for name in methods}
    curve = {name: sum(part['fit_weight'][:, None] * item[name] for part, item in zip(cfg['parts'], estimates))
             for name in methods}
    true_curve = reference.mean(-1)
    curve_mae = {name: np.abs(curve[name] - true_curve).mean(axis=1) for name in methods}
    query_risk = reference
    query_count = query_risk.shape[-1]
    ways = cfg['ways']
    per_class = cfg['queries_per_class']
    draws = cfg['bootstrap_draws']
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    names = ('brier_v4_minus_adaptive', 'brier_local_minus_adaptive',
             'brier_source_minus_adaptive', 'brier_half_minus_adaptive',
             'curve_mae_v4_minus_adaptive', 'curve_mae_local_minus_adaptive',
             'curve_mae_v4_relative_gain')
    bootstraps = []

    for start in range(0, draws, 100):
        batch = min(100, draws - start)
        query_ids = (rng.integers(per_class, size=(batch, ways, per_class))
                     + np.arange(ways)[None, :, None] * per_class).reshape(batch, query_count)
        task_ids = rng.integers(len(query_risk), size=(batch, len(query_risk)))
        weights = np.zeros((batch, query_count))
        np.add.at(weights, (np.arange(batch)[:, None], query_ids), 1 / query_count)
        sampled_brier = {
            name: (weights @ values.T).reshape(batch, len(query_risk))
            for name, values in brier.items()
        }
        sampled_brier = {name: values[np.arange(batch)[:, None], task_ids].mean(axis=1)
                         for name, values in sampled_brier.items()}
        sampled_truth = (weights @ query_risk.reshape(-1, query_count).T).reshape(batch, len(query_risk), -1)
        sampled_truth = sampled_truth[np.arange(batch)[:, None], task_ids]
        sampled_curve = {name: np.abs(curve[name][task_ids] - sampled_truth).mean(axis=(1, 2))
                         for name in methods}
        sampled_curve_gain = sampled_curve['v4'] - sampled_curve['adaptive']
        sampled_curve_relative = sampled_curve_gain / np.maximum(sampled_curve['v4'], cfg['zero_tolerance'])
        bootstraps.append(np.column_stack((
            sampled_brier['v4'] - sampled_brier['adaptive'],
            sampled_brier['local'] - sampled_brier['adaptive'],
            sampled_brier['source'] - sampled_brier['adaptive'],
            sampled_brier['half'] - sampled_brier['adaptive'],
            sampled_curve_gain,
            sampled_curve['local'] - sampled_curve['adaptive'],
            sampled_curve_relative,
        )))

    draws_array = np.concatenate(bootstraps)
    point = np.array([
        np.mean(brier['v4'] - brier['adaptive']),
        np.mean(brier['local'] - brier['adaptive']),
        np.mean(brier['source'] - brier['adaptive']),
        np.mean(brier['half'] - brier['adaptive']),
        np.mean(curve_mae['v4'] - curve_mae['adaptive']),
        np.mean(curve_mae['local'] - curve_mae['adaptive']),
        np.mean(curve_mae['v4'] - curve_mae['adaptive']) / max(np.mean(curve_mae['v4']), cfg['zero_tolerance']),
    ])
    limits = np.percentile(draws_array, [2.5, 97.5], axis=0).T
    return {name: {'point': float(value), 'ci': interval.tolist()}
            for name, value, interval in zip(names, point, limits)}, curve_mae, curve


def run(root, stage, destination):
    assert stage in ('target_fit', 'test')
    config = json.loads((root / 'config.json').read_text())
    method_config = json.loads((root / 'method_v5' / 'config.json').read_text())
    scores_path = root / 'b32' / (stage + '.npz')
    manifest = root / (stage + '.json')
    assert scores_path.is_file() and manifest.is_file()
    if stage == 'test':
        receipt = json.loads((root / 'method_v5' / 'formal_authorization.json').read_text())
        assert receipt['stage'] == 'test' and receipt['method_sha256'] == fingerprint(Path(__file__))
        assert receipt['test_manifest_sha256'] == fingerprint(manifest)
        assert receipt['development_result_sha256'] == fingerprint(root / 'method_v5' / 'target_fit.json')

    raw = load(scores_path)
    assert raw['stage'].item() == stage and raw['model'].item() == method_config['model']
    manifest_sha = fingerprint(manifest)
    assert raw['manifest_sha'].item() == manifest_sha
    source_raw = load(root / 'reference' / 'source_b32.npz')
    fit_domains, _, model, source_stage, source_manifest_sha = read_source(source_raw)
    assert model == method_config['model'] and source_stage == 'fit'
    assert json.loads(raw['design'].item()) == config
    assert config['bootstrap_draws'] == method_config['bootstrap_draws']
    assert config['bootstrap_seed'] == 746133

    target_panel = unpack(raw, method_config['domain'], config)
    references = learn_profiles(fit_domains)
    adaptive_config = dict(config, **method_config)
    estimated = adaptive_curves(raw, target_panel, references, adaptive_config)
    methods = ('adaptive', 'v4', 'local', 'source', 'half')
    policies = {name: [entry[name].argmin(axis=1) for entry in estimated] for name in methods}
    evaluations = {name: eval_policies(target_panel, selected) for name, selected in policies.items()}
    task_ids = np.arange(len(target_panel['hits']))
    for name, selected in policies.items():
        correct = sum(part['test_mask'] & target_panel['hits'][task_ids, index]
                      for part, index in zip(target_panel['parts'], selected))
        np.testing.assert_array_equal(correct, target_panel['hits'][:, 0, :])
    for entry, part, reference in zip(estimated, target_panel['parts'], references):
        np.testing.assert_allclose(entry['v4'], transfer(part, reference), rtol=0, atol=1e-12)

    statistics, curve_mae, _ = bootstrap_differences(
        estimated, evaluations, target_panel['ref'],
        dict(config, parts=target_panel['parts'], bootstrap_seed=method_config['bootstrap_seed'],
             bootstrap_draws=method_config['bootstrap_draws'], zero_tolerance=method_config['zero_tolerance']),
    )
    weights = np.concatenate([entry['local_weight'] for entry in estimated])
    assert np.isfinite(weights).all()
    assert np.all((weights >= method_config['local_weight_minimum']) & (weights <= 1))

    brier_gate = (statistics['brier_v4_minus_adaptive']['point'] >= method_config['min_brier_gain']
                  and statistics['brier_v4_minus_adaptive']['ci'][0] > 0)
    curve_gate = (statistics['curve_mae_v4_relative_gain']['point'] >= method_config['min_curve_relative_gain']
                  and statistics['curve_mae_v4_minus_adaptive']['ci'][0] > 0)
    report = {
        'stage': stage,
        'model': model,
        'manifest_sha256': manifest_sha,
        'source_manifest_sha256': source_manifest_sha,
        'development_result_sha256': (fingerprint(root / 'method_v5' / 'target_fit.json') if stage == 'test' else None),
        'classes': raw['chest_classes'].tolist(),
        'tasks': int(len(raw['chest_episode_seeds'])),
        'query_patients': int(len(raw['chest_target'])),
        'policy_count': int(len(POLICIES)),
        'bootstrap_seed': method_config['bootstrap_seed'],
        'bootstrap_draws': method_config['bootstrap_draws'],
        'adaptive_weight_summary': {
            'mean': float(weights.mean()),
            'median': float(np.median(weights)),
            'min': float(weights.min()),
            'max': float(weights.max()),
        },
        'top1_pct': float(100 * target_panel['hits'][:, 0, :].mean()),
        'risk_curve_mae': {name: float(value.mean()) for name, value in curve_mae.items()},
        'brier': {name: float(value.mean()) for name, value in evaluations.items()},
        'top1_identical': True,
        'statistics': statistics,
        'gate': {'brier': bool(brier_gate), 'curve': bool(curve_gate), 'passed': bool(brier_gate and curve_gate)},
    }
    with Path(destination).open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    array_path = Path(destination).with_suffix('.npz')
    with array_path.open('xb') as handle:
        np.savez_compressed(handle, **{
            'adaptive_local_weight': weights,
            'adaptive_risk_curve': np.stack([entry['adaptive'] for entry in estimated]),
            'v4_risk_curve': np.stack([entry['v4'] for entry in estimated]),
            'local_risk_curve': np.stack([entry['local'] for entry in estimated]),
            'source_risk_curve': np.stack([entry['source'] for entry in estimated]),
            'query_relative_risk': target_panel['ref'],
            **{name + '_brier_by_query': value for name, value in evaluations.items()},
            'adaptive_policy_by_stratum': np.stack(policies['adaptive']),
            'v4_policy_by_stratum': np.stack(policies['v4']),
        })
    print(json.dumps(report, indent=2), flush=True)


def read_source(data):
    from gbcf import DOMAINS

    cfg = json.loads(data['config'].item())
    values = {domain: unpack(data, domain, cfg) for domain in DOMAINS}
    return values, cfg, data['model'].item(), data['stage'].item(), data['manifest_sha'].item()


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    stage = sys.argv[2]
    destination = Path(sys.argv[3]).resolve()
    run(root, stage, destination)
