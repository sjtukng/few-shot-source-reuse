import json
import sys
from pathlib import Path

import numpy as np

from gbcf import DOMAINS, normalized_exp, read_panel


POWERS = np.array([1.,1.25,1.5,1.75,2.,2.25,2.5,3.,3.5,4.,5.,6.,8.,12.])
SMOOTHINGS = np.array([0.,.05,.15])
POLICIES = np.stack(np.meshgrid(POWERS, SMOOTHINGS, indexing='ij'), -1).reshape(-1, 2)
DESCRIPTORS = [np.flatnonzero((POLICIES[:, 0] == power) & (POLICIES[:, 1] == 0))[0] for power in (1.,2.,4.,8.,12.)]


def sample_loss(probs, labels):
    return ((probs - np.eye(probs.shape[-1])[labels]) ** 2).sum(-1)


def posteriors(prob):
    powers, shrink = POLICIES.T
    sharp = normalized_exp(powers[None, :, None, None] * np.log(prob[:, None]))
    forecast = (1 - shrink[None, :, None, None]) * sharp + shrink[None, :, None, None]/prob.shape[-1]
    assert np.all(forecast.argmax(-1) == prob.argmax(-1)[:, None])
    return forecast


def describe(panel):
    valid_label, query_label = panel['val_y'], panel['query_y']
    fold = sample_loss(posteriors(panel['val_vis']), valid_label).mean(-1)
    fold_text = sample_loss(panel['val_text'], valid_label).mean(-1)
    native = sample_loss(posteriors(panel['val_native']), valid_label).mean(-1)
    query = posteriors(panel['query_vis'])
    true = sample_loss(query, query_label)
    true_text = sample_loss(panel['query_text'], query_label)
    features = np.column_stack([np.log(np.maximum(panel['var'].mean(1), 1e-12)), fold[:, DESCRIPTORS]])
    return dict(fold=fold-fold_text[:, None], native=native-fold_text[:, None], true=true,
                relative=true-true_text[:, None], covars=features, hits=query.argmax(-1) == query_label)


def transport(fit, current, kind):
    source = np.concatenate([state['covars'] for state in fit.values()], axis=0)
    current_profile = current['covars']
    target = np.concatenate([state['relative'].mean(-1) for state in fit.values()], axis=0)
    scale = np.maximum(source[:, 1:].std(0), 1e-5)
    profile_distance = np.mean(((current_profile[:, None, 1:] - source[None, :, 1:]) / scale) ** 2, axis=-1) / .40**2
    grouping = ((current_profile[:, None, 0] - source[None, :, 0]) / .20) ** 2
    distance = {'joint': grouping + profile_distance, 'groups_only': grouping, 'no_group': profile_distance}[kind]
    prior = normalized_exp(-distance / 2) @ target
    return .25 * current['fold'] + .75 * prior


def pair_bootstrap(cfg, raw, method, query_relative, brier_eval, rng):
    tasks, candidates, count = query_relative.shape
    ways, per_class, reps = cfg['ways'], cfg['queries_per_class'], cfg['bootstrap_draws']
    output = []
    for start in range(0, reps, 100):
        batch = min(100, reps-start)
        draw = rng.integers(per_class, size=(batch, ways, per_class)) + np.arange(ways)[None, :, None] * per_class
        draw = draw.reshape(batch, count)
        selected = rng.integers(tasks, size=(batch, tasks))
        weights = np.zeros((batch, count))
        np.add.at(weights, (np.arange(batch)[:, None], draw), 1/count)
        reference = (weights @ query_relative.reshape(tasks*candidates, count).T).reshape(batch, tasks, candidates)
        paired = reference[np.arange(batch)[:, None], selected]
        a = np.abs(raw[selected] - paired).mean((1, 2))
        b = np.abs(method[selected] - paired).mean((1, 2))
        evals = (weights @ brier_eval.reshape(-1, count).T).reshape(batch, tasks, 3)
        evals = evals[np.arange(batch)[:, None], selected].mean(1)
        output.append(np.column_stack([a-b, evals]))
    return np.concatenate(output)


def analyze(fit_arrays, heldout_arrays, cfg):
    fit = {domain: describe(fit_arrays[domain]) for domain in DOMAINS}
    target = {domain: describe(heldout_arrays[domain]) for domain in DOMAINS}
    fixed = np.mean([state['true'].mean((0, 2)) for state in fit.values()], axis=0).argmin()
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    draws, results = [], {}
    for domain, panel in target.items():
        observed = panel['relative'].mean(-1)
        real = panel['true']
        task_ids = np.arange(len(real))
        estimates = dict(ordinary_group=panel['fold'], ordinary_image=panel['native'],
                         method=transport(fit, panel, 'joint'),
                         groups_only=transport(fit, panel, 'groups_only'), no_group=transport(fit, panel, 'no_group'))
        picked = {mode: surface.argmin(1) for mode, surface in estimates.items()}
        picked['fixed'] = np.full(len(real), fixed)
        picked['fixed_in_domain'] = np.full(len(real), fit[domain]['true'].mean((0,2)).argmin())
        picked['uncalibrated'] = np.zeros(len(real), dtype=int)
        oracle = real.mean(-1).argmin(1)
        brier = {mode: real[task_ids, indexes] for mode, indexes in picked.items()}
        method = brier['method']
        accuracy_delta = 100 * (panel['hits'][task_ids, picked['method']].astype(float) - panel['hits'][:, fixed])
        paired = np.stack([brier['ordinary_group']-method, brier['fixed']-method, accuracy_delta], axis=1)
        estimates_mae = {mode: np.abs(surface-observed).mean() for mode, surface in estimates.items()}
        delta = [estimates_mae['ordinary_group'] - estimates_mae['method'], *paired.mean((0, 2))]
        boot = pair_bootstrap(cfg, estimates['ordinary_group'], estimates['method'], panel['relative'], paired, rng)
        draws.append(boot)
        results[domain] = dict(delta=delta, ci=np.percentile(boot, [2.5,97.5], axis=0).T.tolist(),
                               curves_mae=estimates_mae, actual_brier={mode: values.mean() for mode, values in brier.items()},
                               oracle_brier=real[task_ids, oracle].mean(),
                               accuracy_pct={mode: 100 * panel['hits'][task_ids, index].mean() for mode, index in picked.items()},
                               policy_choices={mode: np.bincount(indexes, minlength=len(POLICIES)).tolist() for mode, indexes in picked.items()})
    points = np.array([item['delta'] for item in results.values()])
    pooled = points.mean(0)
    combined_ci = np.percentile(np.mean(draws, axis=0), [2.5,97.5], axis=0).T
    percent = pooled[0] / np.mean([item['curves_mae']['ordinary_group'] for item in results.values()])
    curve = percent >= cfg['min_curve_relative_gain'] and (points[:,0] > 0).all() and combined_ci[0,0] > 0
    choice = (pooled[1:3] >= cfg['min_brier_gain']).all() and (points[:,1:3] >= 0).all() and (combined_ci[1:3,0] > 0).all()
    top1 = (points[:,3] >= -cfg['max_accuracy_loss_pp']).all() and combined_ci[3,0] >= -cfg['max_accuracy_loss_pp']
    return dict(method='group_risk_transport', gates=dict(curve=bool(curve),selection=bool(choice),accuracy=bool(top1)),
                passed=bool(curve and choice and top1), pooled=pooled.tolist(), pooled_ci=combined_ci.tolist(),
                relative_curve_mae_decrease=float(percent), fixed=POLICIES[fixed].tolist(), options=POLICIES.tolist(), domains=results,
                delta_order=['MAE_gain','Brier_vs_ordinary_group','Brier_vs_fixed','top1_vs_fixed_pp'])


if __name__ == '__main__':
    fit, cfg, model, fit_stage, fit_sha = read_panel(sys.argv[1])
    held, cfg_held, model_held, held_stage, held_sha = read_panel(sys.argv[2])
    assert cfg == cfg_held and model == model_held and fit_stage == 'fit' and held_stage in ('dev', 'gate')
    outcome = analyze(fit, held, cfg)
    outcome.update(model=model, stage=held_stage, fit_sha=fit_sha, target_sha=held_sha)
    print(json.dumps(outcome, indent=2))
    if len(sys.argv) > 3:
        with Path(sys.argv[3]).open('x') as handle:
            json.dump(outcome, handle, indent=2)
