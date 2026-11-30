"""Verify, report and replay the paired R09 calibration experiment."""

import json
import sys
from pathlib import Path

import numpy as np

from audit_manifest import fingerprint
from calibration_r09 import fit_reference, policy_grid, predict
from evaluate_external import load


CONFIG = Path('config_r09.json')
SUPPORT_KEYS = ('ways', 'groups_per_class', 'views_per_group', 'visual_temperature', 'text_temperature')
CONTROLS = ('v4', 'temperature', 'local_strata')


def verify_scores(raw, manifest, cfg, model, stage):
    assert raw['model'].item() == model and raw['stage'].item() == stage
    assert raw['manifest_sha'].item() == fingerprint(manifest)
    design = json.loads(raw['config' if stage == 'fit' else 'design'].item())
    assert all(design[key] == cfg[key] for key in SUPPORT_KEYS)
    for domain, panel in json.loads(manifest.read_text()).items():
        query_count, = set(map(len, panel['query']))
        assert query_count == panel.get('queries_per_class', query_count)
        targets = np.repeat(np.arange(cfg['ways']), query_count)
        np.testing.assert_array_equal(targets, raw[domain + '_target'])
        np.testing.assert_array_equal(panel['classes'], raw[domain + '_classes'])
        np.testing.assert_array_equal(panel['episode_seeds'], raw[domain + '_episode_seeds'])
        expected = design['tasks'] if stage == 'fit' else cfg['tasks']
        assert len(panel['episodes']) == expected
        assert stage == 'fit' or query_count == cfg['queries_per_class']
    return design


def inputs(stage, model, cfg):
    reference = load(Path(f'inputs/source_{model}.npz'))
    source_cfg = verify_scores(reference, Path('inputs/source.json'), cfg, cfg['models'][model], 'fit')
    target = {}
    for domain in cfg['domains']:
        if stage == 'dev':
            manifest = Path(f'inputs/dev_{domain}.json')
            raw = load(manifest.with_suffix('.npz'))
            verify_scores(raw, manifest, cfg, cfg['models'][model], 'target_fit')
        else:
            manifest = Path('test.json')
            raw = load(Path(model) / 'test.npz')
            verify_scores(raw, manifest, cfg, cfg['models'][model], 'test')
        assert raw['weights_sha'].item() == reference['weights_sha'].item()
        target[domain] = raw
    return reference, source_cfg, target


def paired_draws(panel, cfg, seed):
    names, curve_names = tuple(panel['outcomes']), tuple(panel['curves'])
    losses = np.stack(list(panel['outcomes'].values()), axis=1)
    t, k, n = losses.shape
    q = cfg['queries_per_class']
    assert n == cfg['ways'] * q and t == cfg['tasks']
    truth = panel['truth']
    predictions = np.stack(list(panel['curves'].values()), axis=1)
    generator = np.random.default_rng(seed)
    draw_loss, draw_curves = [], []
    for start in range(0, cfg['bootstrap_draws'], 100):
        batch = min(100, cfg['bootstrap_draws'] - start)
        ids = generator.integers(q, size=(batch, cfg['ways'], q)) + np.arange(cfg['ways'])[None, :, None] * q
        task_ids = generator.integers(t, size=(batch, t))
        weights = np.zeros((batch, n))
        np.add.at(weights, (np.arange(batch)[:, None], ids.reshape(batch, n)), 1 / n)
        scores = (weights @ losses.reshape(t * k, n).T).reshape(batch, t, k)
        estimates = (weights @ truth.reshape(-1, n).T).reshape(batch, t, truth.shape[1])
        scores = scores[np.arange(batch)[:, None], task_ids]
        estimates = estimates[np.arange(batch)[:, None], task_ids, None, :]
        active = predictions[task_ids]
        absolute = np.abs(active - estimates).mean((1, 3))
        centred = np.abs((active - active[..., :1]) - (estimates - estimates[..., :1])).mean((1, 3))
        draw_loss.append(scores.mean(1))
        draw_curves.append(np.stack((absolute, centred), axis=-1))
    brier = dict(zip(names, losses.mean((0, 2)).tolist()))
    empirical = truth.mean(-1)[:, None, :]
    point_abs = np.abs(predictions - empirical).mean((0, 2))
    point_center = np.abs((predictions - predictions[..., :1]) - (empirical - empirical[..., :1])).mean((0, 2))
    mae = dict(zip(curve_names, np.stack((point_abs, point_center), axis=-1).tolist()))
    b_draw = dict(zip(names, np.concatenate(draw_loss).T))
    c_draw = dict(zip(curve_names, np.concatenate(draw_curves).transpose(1, 0, 2)))
    return brier, mae, b_draw, c_draw


def interval(point, draws):
    return dict(point=float(point), ci=np.percentile(draws, [2.5, 97.5]).tolist())


def summarize(stage, model, rows, cfg, candidates):
    def contrasts(records):
        values, _, draws, _ = records
        return {candidate: {control: interval(values[control] - values[candidate], draws[control] - draws[candidate])
                            for control in CONTROLS} for candidate in candidates}

    def curve_gains(records):
        _, m, _, draw = records
        if 'paired_residual' not in m:
            return {}
        observed = m['paired_residual']
        return {
            'absolute_vs_ordinary': interval(m['ordinary'][0]-observed[0], draw['ordinary'][:, 0]-draw['paired_residual'][:, 0]),
            'centered_vs_extended': interval(m['extended_absolute'][1]-observed[1],
                                             draw['extended_absolute'][:, 1]-draw['paired_residual'][:, 1])}

    aggregated = [{key: np.mean([entry[component][key] for entry in rows.values()], axis=0)
                   for key in next(iter(rows.values()))[component]} for component in range(4)]
    pooled = contrasts(aggregated)
    domains = {domain: contrasts(row) for domain, row in rows.items()}
    margin = cfg['noninferiority_margin']
    gates = {}
    for candidate in candidates:
        efficacy = pooled[candidate]['v4']['point'] >= cfg['min_gain_vs_v4'] and pooled[candidate]['v4']['ci'][0] > 0
        protects = {domain: all(domains[domain][candidate][control]['ci'][0] >= -margin for control in CONTROLS)
                    for domain in domains}
        above_simple = all(pooled[candidate][control]['point'] >= cfg['min_gain_vs_v4'] and
                           pooled[candidate][control]['ci'][0] > 0 for control in CONTROLS[1:])
        gates[candidate] = dict(passed=bool(efficacy and all(protects.values())), efficacy=bool(efficacy),
                                protects=protects, superior_to_both_simple=bool(above_simple))
    declared = next((candidate for candidate in candidates if gates[candidate]['passed']), None)
    curve_effects = curve_gains(aggregated)
    if curve_effects:
        absolute = curve_effects['absolute_vs_ordinary']
        relative_gain = float(absolute['point'] / aggregated[1]['ordinary'][0])
        curve_effects.update(relative_absolute_gain=relative_gain,
                             meets_original_mae_gate=bool(relative_gain >= cfg['relative_mae_gate'] and absolute['ci'][0] > 0
                                                          and all(r[1]['ordinary'][0] > r[1]['paired_residual'][0] for r in rows.values())))
    return dict(stage=stage, model=model, gates=gates, qualified=declared,
                config_sha256=fingerprint(CONFIG), formal_manifest_sha256=fingerprint(Path('test.json')),
                pooled_brier={key: float(value) for key, value in aggregated[0].items()},
                pooled_contrasts=pooled, pooled_curve_gains=curve_effects,
                domains={name: dict(brier=rows[name][0], curve_mae=rows[name][1], curve_gains=curve_gains(rows[name]),
                                    contrasts=domains[name]) for name in domains})


def authorize(cfg):
    receipt = json.loads(Path('dev/summary.json').read_text())
    assert receipt['stage'] == 'dev' and receipt['model'] == 'b32'
    assert receipt['config_sha256'] == fingerprint(CONFIG)
    assert receipt['formal_manifest_sha256'] == fingerprint(Path('test.json'))
    candidates = cfg['candidate_order']
    eligible = next((tag for tag in candidates if receipt['gates'][tag]['passed']), None)
    assert eligible and receipt['qualified'] == eligible, 'Formal test requires a passing development receipt'
    return eligible


def run(stage, model, cfg):
    assert stage in ('dev', 'formal') and model in cfg['models']
    assert stage != 'dev' or model == 'b32'
    selected = authorize(cfg) if stage == 'formal' else None
    source, cfg_source, targets = inputs(stage, model, cfg)
    grid = policy_grid(cfg['extra_powers'])
    bank, legacy = fit_reference(source, cfg_source, grid)
    assert len(grid) == 54
    rows, panels = {}, {}
    for index, (domain, raw) in enumerate(targets.items()):
        panels[domain] = predict(raw, domain, cfg, grid, bank, legacy, selected)
        rows[domain] = paired_draws(panels[domain], cfg, cfg['bootstrap_seed'] + index)
        print(stage, model, domain, 'Brier', rows[domain][0], flush=True)
    report = summarize(stage, model, rows, cfg, [selected] if selected else cfg['candidate_order'])
    output = Path('dev') if stage == 'dev' else Path(model) / 'formal'
    output.mkdir()
    for domain, panel in panels.items():
        details = report['domains'][domain]
        details.update(nll=panel['nll'], mean_max_probability=panel['confidence'], top1_pct=panel['base_accuracy'],
                       rank_preserved=True, source_weight_mean=float(panel['weights'].mean()),
                       source_weight_median=float(np.median(panel['weights'])),
                       source_weight_cap_fraction=float(np.mean(panel['weights'] == cfg['source_weight'])),
                       powers_below_one={name: float((grid[choice, 0] < 1).mean())
                                         for name, choice in panel['choices'].items()})
        with (output / f'{domain}_paired.npz').open('xb') as handle:
            scores = dict(panel['outcomes'], **{'choice_' + name: value for name, value in panel['choices'].items()})
            estimates = {'curve_' + name: value for name, value in panel['curves'].items()}
            raw = targets[domain]
            np.savez_compressed(handle, **scores, **estimates, query_curve=panel['truth'], labels=panel['labels'],
                                source_weight=panel['weights'], policies=grid, task_seeds=raw[domain + '_episode_seeds'],
                                scores_manifest_sha=raw['manifest_sha'].item())
    report['selected_for_formal'] = selected
    with (output / 'summary.json').open('x') as handle:
        json.dump(report, handle, indent=2)
    print('stage', stage, 'model', model, 'gates', report['gates'], 'qualifier', report['qualified'], flush=True)


if __name__ == '__main__':
    config = json.loads(CONFIG.read_text())
    if sys.argv[1:] == ['authorize']:
        print(authorize(config))
    else:
        run(*sys.argv[1:], config)
