"""Grouped calibrators and matched controls for R09."""

import numpy as np

from evaluate_external import chosen_risk, risk_diagonal
from gbcf import normalized_exp, packet_probability
from group_risk import POLICIES, SMOOTHINGS, sample_loss
from stratified import conditional, learn_profiles, source_spread, unpack


def policy_grid(extra_powers):
    extras = np.array([(power, smoothing) for power in extra_powers for smoothing in SMOOTHINGS])
    return np.concatenate((POLICIES, extras))


def posteriors(probabilities, policies):
    powers, shrink = policies.T
    sharp = normalized_exp(powers[None, :, None, None] * np.log(probabilities[:, None]))
    return (1 - shrink[None, :, None, None]) * sharp + shrink[None, :, None, None] / sharp.shape[-1]


def support_state(cosine, text_scores, cfg, policies):
    groups, ways, views = (cfg[key] for key in ('groups_per_class', 'ways', 'views_per_group'))
    rows = groups * ways * views
    assert cosine.shape[1:] == (rows, groups, ways, views)
    packets = packet_probability(cosine.astype(float), cfg['visual_temperature'])
    means, variance, spread = [], [], []
    for held in range(groups):
        block = slice(held * ways * views, (held + 1) * ways * views)
        remaining = np.arange(groups) != held
        other = packets[:, block][:, :, remaining]
        means.append(other.mean(2))
        variance.append(other.var(2, ddof=1).sum(-1))
        spread.append(source_spread(cosine[:, block][:, :, remaining].astype(float), means[-1]))
    base, spread = np.concatenate(means, 1), np.concatenate(spread, 1)
    threshold = np.median(spread, axis=1)
    high = spread > threshold[:, None]
    masks = (~high, high)
    labels = np.tile(np.repeat(np.arange(ways), views), groups)
    loss = sample_loss(posteriors(base, policies), labels)
    text_loss = sample_loss(normalized_exp(text_scores.astype(float) * cfg['text_temperature']), labels)
    relative = loss - text_loss[:, None]
    log_variance = np.log(np.maximum(np.concatenate(variance, 1).mean(1), 1e-12))
    anchors = [int(np.flatnonzero((policies[:, 0] == power) & (policies[:, 1] == 0))[0])
               for power in (0.25, 0.5, 2, 4)]
    held = [conditional(loss, mask) for mask in masks]
    profiles = [np.column_stack((log_variance, curve[:, 0], curve[:, anchors] - curve[:, :1], threshold))
                for curve in held]
    return dict(base=base, loss=loss, relative=relative, masks=masks, threshold=threshold,
                profiles=profiles, fold_rel=[conditional(relative, mask) for mask in masks])


def query_state(raw, domain, cfg, support, policies):
    cosine = raw[domain + '_query_cos'].astype(float)
    packets = packet_probability(cosine, cfg['visual_temperature'])
    base = packets.mean(2)
    high = source_spread(cosine, base) > support['threshold'][:, None]
    labels = raw[domain + '_target']
    probabilities = posteriors(base, policies)
    loss = sample_loss(probabilities, labels)
    text = normalized_exp(raw[domain + '_query_text'].astype(float) * cfg['text_temperature'])
    relative = loss - sample_loss(text, labels)[None, None]
    return dict(base=base, packets=packets, masks=(~high, high), labels=labels,
                probabilities=probabilities, loss=loss, relative=relative)


def support_from(raw, domain, cfg, policies):
    return support_state(raw[domain + '_support_cos'], raw[domain + '_support_text'], cfg, policies)


def paired_budget_effect(query, policies):
    packets, labels = query['packets'], query['labels']
    groups = packets.shape[2]
    leave_losses = [sample_loss(posteriors(packets[:, :, np.arange(groups) != h].mean(2), policies), labels)
                    for h in range(groups)]
    difference = query['loss'] - np.mean(leave_losses, axis=0)
    return difference - difference[:, :1]


def distances(observed, source, scale):
    squared = ((observed[:, None] - source[None]) / scale) ** 2
    return squared[:, :, 0] / .4 ** 2 + squared[:, :, 1:].mean(-1) / .5 ** 2


def reference_bank(raw, cfg, policies):
    domains = ('plant', 'dota')
    set_by_domain = []
    for domain in domains:
        support = support_from(raw, domain, cfg, policies)
        query = query_state(raw, domain, cfg, support, policies)
        residual = paired_budget_effect(query, policies)
        strata = [dict(profile=profile, absolute=conditional(query['relative'], mask),
                       residual=conditional(residual, mask), fixed=(query['loss'] * mask[:, None]).mean((0, 2)))
                  for profile, mask in zip(support['profiles'], query['masks'])]
        set_by_domain.append(strata)
    banks = []
    for left, right in zip(*set_by_domain):
        joined = {key: np.concatenate((left[key], right[key])) for key in ('profile', 'absolute', 'residual')}
        scale = joined['profile'].std(0).clip(1e-4)
        cross_domain = distances(left['profile'], right['profile'], scale)
        cutoff = float(np.median(np.r_[cross_domain.min(0), cross_domain.min(1)]))
        banks.append(dict(joined, scale=scale, cutoff=cutoff,
                          fixed=int(np.argmin((left['fixed'] + right['fixed']) / 2))))
    return banks


def selectors(support, bank, cfg, policies):
    risk, masks = support['loss'], support['masks']
    task_count = risk.shape[0]
    temperature = np.flatnonzero(policies[:, 1] == 0)
    task_temperature = temperature[risk[:, temperature].mean(-1).argmin(1)]
    local_curves = [conditional(risk, mask) for mask in masks]
    choices = {'identity': np.zeros((task_count, 2, 1), dtype=int),
               'temperature': np.repeat(task_temperature[:, None, None], 2, axis=1),
               'local_strata': np.stack([curve.argmin(1) for curve in local_curves], 1)[..., None],
               'source_fixed': np.broadcast_to([part['fixed'] for part in bank], (task_count, 2))[..., None]}
    curves = {'paired_residual': [], 'ungated_residual': [], 'extended_absolute': []}
    weights = []
    for held, profile, state in zip(support['fold_rel'], support['profiles'], bank):
        distance = distances(profile, state['profile'], state['scale'])
        kernel = normalized_exp(-distance / 2)
        nearest = distance.min(1)
        cutoff = max(state['cutoff'], 1e-12)
        source_weight = cfg['source_weight']
        rho = source_weight * np.sqrt(cutoff / np.maximum(nearest, cutoff))
        mean_delta = kernel @ state['residual']
        weights.append(rho)
        curves['paired_residual'].append(held + rho[:, None] * mean_delta)
        curves['ungated_residual'].append(held + source_weight * mean_delta)
        curves['extended_absolute'].append((1 - source_weight) * held + source_weight * (kernel @ state['absolute']))
    for name, parts in curves.items():
        choices[name] = np.stack([curve.argmin(1) for curve in parts], 1)[..., None]

    per_fold = risk.shape[-1] // cfg['groups_per_class']
    fold_id = np.arange(risk.shape[-1]) // per_fold
    stratified, global_choice = [], []
    for removed in range(cfg['groups_per_class']):
        keep = fold_id != removed
        part = risk[:, :, keep]
        stratified.append(np.stack([conditional(part, mask[:, keep]).argmin(1) for mask in masks], 1))
        global_choice.append(np.repeat(part.mean(-1).argmin(1)[:, None], 2, axis=1))
    choices['fold_mixture'] = np.stack(stratified, -1)
    choices['global_mixture'] = np.stack(global_choice, -1)
    return choices, curves, np.stack(weights, 1)


def probabilities_for(query, selected):
    probabilities = query['probabilities']
    task = np.arange(len(probabilities))[:, None]
    selected_low = probabilities[task, selected[:, 0]].mean(axis=1)
    selected_high = probabilities[task, selected[:, 1]].mean(axis=1)
    return np.where(query['masks'][1][..., None], selected_high, selected_low)


def fit_reference(raw, cfg_source, policies):
    legacy = learn_profiles({domain: unpack(raw, domain, cfg_source) for domain in ('plant', 'dota')})
    return reference_bank(raw, cfg_source, policies), legacy


def predict(raw, domain, cfg, policies, bank, legacy_bank, selected=None):
    support = support_from(raw, domain, cfg, policies)
    active_choices, curves, weights = selectors(support, bank, cfg, policies)
    query = query_state(raw, domain, cfg, support, policies)
    legacy_panel = unpack(raw, domain, cfg)
    for mask, part in zip(query['masks'], legacy_panel['parts']):
        np.testing.assert_array_equal(mask, part['test_mask'])
    v4_curves = chosen_risk(legacy_panel, legacy_bank)
    active_choices['v4'] = np.stack([curve.argmin(1) for curve in v4_curves], 1)[..., None]
    if selected == 'paired_residual':
        del active_choices['fold_mixture'], active_choices['global_mixture']
    if selected == 'fold_mixture':
        del active_choices['paired_residual'], active_choices['ungated_residual']
    policy_count = len(POLICIES)
    curve_predictions = {'ordinary': legacy_panel['fold_rel'], 'v4': risk_diagonal(legacy_panel, v4_curves)}
    for name, parts in curves.items():
        if name in active_choices:
            curve_predictions[name] = sum(mask.mean(1)[:, None] * curve[:, :policy_count]
                                          for mask, curve in zip(support['masks'], parts))
    base_ranks = query['base'].argmax(-1)
    outcomes, nll, confidence = {}, {}, {}
    for name, decision in active_choices.items():
        calibrated = probabilities_for(query, decision)
        np.testing.assert_array_equal(calibrated.argmax(-1), base_ranks)
        np.testing.assert_allclose(calibrated.sum(-1), 1, rtol=0, atol=1e-12)
        outcomes[name] = sample_loss(calibrated, query['labels'])
        nll[name] = float(-np.log(calibrated[:, np.arange(len(query['labels'])), query['labels']]).mean())
        confidence[name] = float(calibrated.max(-1).mean())
    return dict(outcomes=outcomes, nll=nll, confidence=confidence, choices=active_choices,
                curves=curve_predictions, truth=query['relative'][:, :policy_count], labels=query['labels'],
                base_accuracy=float(100 * (base_ranks == query['labels']).mean()), weights=weights)
