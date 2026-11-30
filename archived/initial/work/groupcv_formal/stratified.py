import json
import sys
from pathlib import Path

import numpy as np

from gbcf import DOMAINS, data_panel, normalized_exp
from group_risk import DESCRIPTORS, POLICIES, posteriors, sample_loss


def source_spread(cosines, prediction):
    labels = prediction.argmax(-1)
    relevant = np.take_along_axis(cosines, labels[:, :, None, None, None], axis=-2)[..., 0, :]
    return relevant.max(-1).std(-1)


def conditional(loss, mask):
    return ((loss*mask[:, None]).sum(-1) + .1*loss.mean(-1))/(mask[:, None].sum(-1) + .1)


def unpack(data, domain, cfg):
    panel = data_panel(data, domain, cfg)
    support = data[domain+'_support_cos'].astype(float)
    query = data[domain+'_query_cos'].astype(float)
    number = cfg['groups_per_class']
    rows = cfg['ways']*cfg['views_per_group']
    val_spread = []
    for withheld in range(number):
        selected = slice(withheld*rows, (withheld+1)*rows)
        other = np.arange(number) != withheld
        val_spread.append(source_spread(support[:, selected][:, :, other], panel['val_vis'][:, selected]))
    val_spread = np.concatenate(val_spread, 1)
    threshold = np.median(val_spread, axis=1)
    val_high = val_spread > threshold[:, None]
    query_high = source_spread(query, panel['query_vis']) > threshold[:, None]
    val_heads, query_heads = posteriors(panel['val_vis']), posteriors(panel['query_vis'])
    val_loss = sample_loss(val_heads, panel['val_y'])
    query_loss = sample_loss(query_heads, panel['query_y'])
    val_text = sample_loss(panel['val_text'], panel['val_y'])[:, None]
    query_text = sample_loss(panel['query_text'], panel['query_y'])[:, None]
    log_disagreement = np.log(np.maximum(panel['var'].mean(1), 1e-12))
    partition = []
    for bin_value in (False, True):
        val_mask, query_mask = val_high == bin_value, query_high == bin_value
        held_risk = conditional(val_loss, val_mask)
        partition.append(dict(fold=held_risk, fold_rel=held_risk-conditional(val_text, val_mask),
                              query_rel=conditional(query_loss-query_text, query_mask),
                              profile=np.column_stack([log_disagreement, held_risk[:, DESCRIPTORS], threshold]),
                              test_mask=query_mask, fit_weight=val_mask.mean(-1)))
    return dict(parts=partition, fold=val_loss.mean(-1), true=query_loss,
                fold_rel=(val_loss-val_text).mean(-1), ref=query_loss-query_text,
                hits=query_heads.argmax(-1) == panel['query_y'])


def learn_profiles(data):
    profiles = []
    for stratum in range(2):
        features = np.concatenate([entry['parts'][stratum]['profile'] for entry in data.values()])
        target = np.concatenate([entry['parts'][stratum]['query_rel'] for entry in data.values()])
        shape = features.std(0).clip(.0001)
        profiles.append((features, target, shape))
    return profiles


def transfer(observed, reference):
    features, targets, scale = reference
    covariates = observed['profile']
    differences = ((covariates[:, None] - features[None])/scale)**2
    distance = differences[:, :, 0]/.4**2 + differences[:, :, 1:].mean(-1)/.5**2
    return .25*observed['fold_rel'] + .75*normalized_exp(-distance/2) @ targets


def fixed_policy(data):
    outcomes = []
    for stratum in range(2):
        score = np.mean([(value['true']*value['parts'][stratum]['test_mask'][:, None]).mean((0,2))
                        for value in data.values()], axis=0)
        outcomes.append(int(score.argmin()))
    return outcomes


def paired_intervals(cfg, forecast, ordinary, reference, score_deltas, rng):
    tasks, policies, samples = reference.shape
    contrasts = score_deltas.shape[1]
    classes, count, draws = cfg['ways'], cfg['queries_per_class'], cfg['bootstrap_draws']
    results = []
    for start in range(0, draws, 100):
        batch = min(100, draws-start)
        ids = (rng.integers(count, size=(batch, classes, count)) + np.arange(classes)[None,:,None]*count).reshape(batch, samples)
        task_ids = rng.integers(tasks, size=(batch, tasks))
        weights = np.zeros((batch, samples))
        np.add.at(weights, (np.arange(batch)[:,None], ids), 1/samples)
        truth = (weights @ reference.reshape(-1, samples).T).reshape(batch, tasks, policies)
        truth = truth[np.arange(batch)[:,None], task_ids]
        risk_delta = (np.abs(ordinary[task_ids]-truth)-np.abs(forecast[task_ids]-truth)).mean((1,2))
        difference = (weights @ score_deltas.reshape(-1, samples).T).reshape(batch, tasks, contrasts)
        results.append(np.column_stack([risk_delta, difference[np.arange(batch)[:,None], task_ids].mean(1)]))
    return np.concatenate(results)


def evaluate(fit, observed, cfg):
    source = learn_profiles(fit)
    fixed_choice = fixed_policy(fit)
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    results, draws = {}, []
    for domain, panel in observed.items():
        chosen = [transfer(entry, state) for entry, state in zip(panel['parts'], source)]
        predicted_risk = sum(entry['fit_weight'][:, None] * curve for entry, curve in zip(panel['parts'], chosen))
        baseline = panel['fold_rel']
        true = panel['true']
        idx = np.arange(len(true))
        domain_fixed = fixed_policy({domain: fit[domain]})
        coarse_index = panel['fold'].argmin(1)
        choices = dict(method=[each.argmin(1) for each in chosen],
                       ordinary_coarse=[coarse_index, coarse_index],
                       ordinary_strata=[entry['fold'].argmin(1) for entry in panel['parts']],
                       fixed=[np.full(len(idx), index) for index in fixed_choice],
                       fixed_in_domain=[np.full(len(idx), index) for index in domain_fixed])
        sample_results, sample_hits = {}, {}
        for name, policy in choices.items():
            sample_results[name] = sum(entry['test_mask'] * true[idx, index] for entry, index in zip(panel['parts'], policy))
            sample_hits[name] = sum(entry['test_mask'] & panel['hits'][idx, index] for entry, index in zip(panel['parts'], policy))
        delta = np.stack([sample_results[name] - sample_results['method'] for name in ('ordinary_coarse', 'ordinary_strata', 'fixed')] +
                         [100*(sample_hits['method'].astype(float) - sample_hits['fixed'])], axis=1)
        truth = panel['ref'].mean(-1)
        old_mae = np.abs(baseline-truth).mean()
        new_mae = np.abs(predicted_risk-truth).mean()
        simulated = paired_intervals(cfg, predicted_risk, baseline, panel['ref'], delta, rng)
        draws.append(simulated)
        results[domain] = dict(delta=[old_mae-new_mae, *delta.mean((0,2))], curve_mae=[old_mae,new_mae],
                               ci=np.percentile(simulated,[2.5,97.5],axis=0).T.tolist(),
                               brier={name: outcome.mean() for name, outcome in sample_results.items()},
                               accuracy_pct={name:100*outcome.mean() for name,outcome in sample_hits.items()},
                               query_high_fraction=float(panel['parts'][1]['test_mask'].mean()),
                               selected_indexes={name:[item.tolist() for item in policy] for name,policy in choices.items()})
    points = np.asarray([result['delta'] for result in results.values()])
    pooled = points.mean(0)
    combined_ci = np.percentile(np.mean(draws, axis=0), [2.5,97.5],axis=0).T
    frac = float(pooled[0] / np.mean([result['curve_mae'][0] for result in results.values()]))
    curve = frac >= cfg['min_curve_relative_gain'] and (points[:,0] > 0).all() and combined_ci[0,0] > 0
    choice = (pooled[1:4] >= cfg['min_brier_gain']).all() and (points[:,1:4] >= 0).all() and (combined_ci[1:4,0] > 0).all()
    accuracy = (points[:,4] >= -cfg['max_accuracy_loss_pp']).all() and combined_ci[4,0] >= -cfg['max_accuracy_loss_pp']
    return dict(method='source_spread_stratified_calibration', passed=bool(curve and choice and accuracy),
                gates=dict(curve=bool(curve), selection=bool(choice), accuracy=bool(accuracy)),
                fixed_policies=POLICIES[fixed_choice].tolist(), policies=POLICIES.tolist(),
                relative_curve_mae_decrease=frac, pooled=pooled.tolist(), pooled_ci=combined_ci.tolist(), domains=results,
                columns=['curve_mae_gain','brier_vs_ordinary_coarse','brier_vs_ordinary_strata','brier_vs_fixed','top1_vs_fixed_pp'])


def load(path):
    with np.load(path) as raw:
        cfg = json.loads(raw['config'].item())
        results = {domain: unpack(raw, domain, cfg) for domain in DOMAINS}
        return results, cfg, raw['model'].item(), raw['stage'].item(), raw['manifest_sha'].item()


if __name__ == '__main__':
    fit, cfg, model, stage_fit, sha_fit = load(sys.argv[1])
    observed, cfg_target, model_target, stage, sha = load(sys.argv[2])
    assert cfg == cfg_target and model == model_target and stage_fit == 'fit' and stage in ('dev', 'gate')
    result = evaluate(fit, observed, cfg)
    result.update(model=model, stage=stage, fit_sha=sha_fit, target_sha=sha)
    print(json.dumps(result, indent=2))
    if len(sys.argv) > 3:
        with Path(sys.argv[3]).open('x') as target:
            json.dump(result, target, indent=2)
