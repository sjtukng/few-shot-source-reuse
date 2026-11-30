"""Select frozen transport only when cross-packet labels supply evidence."""

import numpy as np

from calibration_r09 import probabilities_for, query_state, support_from
from evaluate_external import chosen_risk, risk_diagonal
from gbcf import packet_probability
from group_risk import POLICIES, sample_loss
from stratified import conditional, learn_profiles, unpack


def fit_reference(raw, cfg, policies):
    return None, learn_profiles({domain: unpack(raw, domain, cfg) for domain in ('plant', 'dota')})


def skill_gate(identity_loss, groups, classes):
    skill = (1.0 - 1.0 / classes) - identity_loss.reshape(len(identity_loss), groups, -1).mean(-1)
    deleted_means = (skill.sum(1, keepdims=True) - skill) / (groups - 1)
    return skill, (deleted_means > 0).all(1), skill.mean(1) > 0


def permutation_counts(packets, permutations, ways, views):
    batch, groups, _ = permutations.shape
    rows = ways * views
    result = np.zeros((len(packets), batch), dtype=int)
    for held in range(groups):
        block = packets[:, held * rows:(held + 1) * rows]
        remaining = [index for index in range(groups) if index != held]
        scores = sum(block[:, :, j][:, :, permutations[:, j]] for j in remaining)
        renamed = permutations[:, held].argsort(-1)[:, np.repeat(np.arange(ways), views)]
        result += (scores.argmax(-1) == renamed.T[None]).sum(1)
    return result


def permutation_evidence(cosine, base, cfg):
    ways, groups, views = (cfg[key] for key in ('ways', 'groups_per_class', 'views_per_group'))
    steps = cfg['permutation_draws']
    rng = np.random.default_rng(cfg['permutation_seed'])
    permutations = np.stack([[np.arange(ways), *(rng.permutation(ways) for _ in range(groups - 1))]
                             for _ in range(steps)])
    packets = packet_probability(cosine.astype(float), cfg['visual_temperature'])
    labels = np.tile(np.repeat(np.arange(ways), views), groups)
    observed = (base.argmax(-1) == labels).sum(1)
    extreme = np.zeros(len(base), dtype=int)
    for part in np.array_split(permutations, (steps + 24) // 25):
        scores = permutation_counts(packets, part, ways, views)
        extreme += (scores >= observed[:, None]).sum(1)
    return (1 + extreme) / (steps + 1), observed / len(labels)


def predict(raw, domain, cfg, policies, bank, legacy_bank, selected=None):
    support = support_from(raw, domain, cfg, policies)
    query = query_state(raw, domain, cfg, support, policies)
    legacy = unpack(raw, domain, cfg)
    for mask, part in zip(query['masks'], legacy['parts']):
        np.testing.assert_array_equal(mask, part['test_mask'])
    v4_curves = chosen_risk(legacy, legacy_bank)
    v4 = np.stack([curve.argmin(1) for curve in v4_curves], 1)[..., None]
    identity = np.zeros_like(v4)
    risk, masks = support['loss'], support['masks']
    powers_only = np.flatnonzero(policies[:, 1] == 0)
    temperature = powers_only[risk[:, powers_only].mean(-1).argmin(1)]
    local = np.stack([conditional(risk, mask).argmin(1) for mask in masks], 1)[..., None]
    skill, use_v4, _ = skill_gate(risk[:, 0], cfg['groups_per_class'], cfg['ways'])
    tail, held_accuracy = permutation_evidence(raw[domain + '_support_cos'], support['base'], cfg)
    routes = {'skill_guard': use_v4,
              'permutation_guard': use_v4 & (tail <= cfg['permutation_alpha']),
              'accuracy_guard': use_v4 & (held_accuracy >= cfg['min_held_top1'])}
    choices = dict(identity=identity, v4=v4, temperature=np.repeat(temperature[:, None, None], 2, axis=1),
                   local_strata=local, fixed_half_mix=np.concatenate((identity, v4), -1))
    if selected:
        routes = {name: route for name, route in routes.items() if name in ('skill_guard', selected)}
    choices.update({name: np.where(route[:, None, None], v4, identity) for name, route in routes.items()})
    ranks = query['base'].argmax(-1)
    outcomes, nll, confidence = {}, {}, {}
    for name, decision in choices.items():
        calibrated = probabilities_for(query, decision)
        np.testing.assert_array_equal(calibrated.argmax(-1), ranks)
        np.testing.assert_allclose(calibrated.sum(-1), 1, rtol=0, atol=1e-12)
        outcomes[name] = sample_loss(calibrated, query['labels'])
        nll[name] = float(-np.log(calibrated[:, np.arange(len(query['labels'])), query['labels']]).mean())
        confidence[name] = float(calibrated.max(-1).mean())
    curves = {'ordinary': legacy['fold_rel'], 'v4': risk_diagonal(legacy, v4_curves)}
    return dict(outcomes=outcomes, nll=nll, confidence=confidence, choices=choices, curves=curves,
                truth=query['relative'][:, :len(POLICIES)], labels=query['labels'],
                base_accuracy=float(100 * (ranks == query['labels']).mean()), packet_skill=skill,
                routes=routes, permutation_tail=tail, held_accuracy=held_accuracy)
