"""Check the group-permutation rule before running development."""

import json
from pathlib import Path

import numpy as np

from calibration_r09 import policy_grid, support_from
from evaluate_external import chosen_risk, eval_policies
from gbcf import packet_probability
from guard_r11 import fit_reference, permutation_counts, predict, skill_gate
from stratified import unpack
from study_r11 import authorize, inputs


def check_permutations(raw, cfg, grid, rng):
    cosine = raw['chest_support_cos'][:2]
    subset = dict(raw, chest_support_cos=cosine, chest_support_text=raw['chest_support_text'][:2])
    posterior = support_from(subset, 'chest', cfg, grid)['base']
    count = cfg['groups_per_class']
    ways, views = cfg['ways'], cfg['views_per_group']
    packets = packet_probability(cosine.astype(float), cfg['visual_temperature'])
    rows = ways * views
    labels = np.repeat(np.arange(ways), views)
    permutations = np.stack([np.tile(np.arange(ways), (count, 1)),
                             np.stack([rng.permutation(ways) for _ in range(count)])])
    brute = np.zeros((len(packets), len(permutations)), dtype=int)
    for task, cases in enumerate(packets):
        for draw, perm in enumerate(permutations):
            for held in range(count):
                score = sum(cases[held*rows:(held+1)*rows, member][:, perm[member]]
                            for member in range(count) if member != held)
                label = perm[held].argsort()[labels]
                brute[task, draw] += (score.argmax(-1) == label).sum()
    np.testing.assert_array_equal(brute, permutation_counts(packets, permutations, ways, views))
    np.testing.assert_array_equal(brute[:, 0], (posterior.argmax(-1) == np.tile(labels, count)).sum(1))


def main():
    cfg = json.loads(Path('config_r11.json').read_text())
    loss = .8 - np.repeat(np.array([[.10, .10, .10, .10], [-.10, -.10, -.10, -.10],
                                    [.10, .10, .10, -.29], [0, 0, 0, 0]]), 2, axis=1)
    _, robust, mean = skill_gate(loss, 4, 5)
    np.testing.assert_array_equal(robust, [True, False, False, False])
    np.testing.assert_array_equal(mean, [True, False, True, False])
    assert not list(Path('.').glob('*/test.npz')) and not Path('dev').exists()
    try:
        authorize(cfg)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('Formal runner accepted a missing development receipt')
    reference, source_cfg, targets = inputs('dev', 'b32', cfg)
    grid = policy_grid(cfg['extra_powers'])
    rng = np.random.default_rng(83310)
    shape = targets['chest']
    domain = 'chest'
    fake = {key: rng.uniform(-.3, .5, shape[key].shape).astype('f') for key in
            ('chest_query_cos', 'chest_support_cos', 'chest_query_text', 'chest_support_text')}
    fake['chest_target'] = shape['chest_target']
    check_permutations(fake, cfg, grid, rng)
    bank, legacy = fit_reference(reference, source_cfg, grid)
    result = predict(fake, domain, cfg, grid, bank, legacy)
    query_permutation = rng.permutation(len(fake['chest_target']))
    shuffled = dict(fake, chest_query_text=fake['chest_query_text'][query_permutation],
                    chest_query_cos=fake['chest_query_cos'][:, query_permutation],
                    chest_target=(fake['chest_target'][query_permutation] + 1) % cfg['ways'])
    second = predict(shuffled, domain, cfg, grid, bank, legacy)
    for name in result['choices']:
        np.testing.assert_array_equal(result['choices'][name], second['choices'][name])
    for name, route in result['routes'].items():
        np.testing.assert_array_equal(route, second['routes'][name])
        assert np.all(~route | result['routes']['skill_guard'])
    frozen = unpack(fake, domain, cfg)
    expected = eval_policies(frozen, [curve.argmin(1) for curve in chosen_risk(frozen, legacy)])
    np.testing.assert_allclose(expected, result['outcomes']['v4'], atol=1e-12, rtol=0)
    for name, route in result['routes'].items():
        route_loss = np.where(route[:, None], result['outcomes']['v4'], result['outcomes']['identity'])
        np.testing.assert_array_equal(route_loss, result['outcomes'][name])
    print('PASS zero and positive skill, delete-one stability, uniform fallback boundary, label independence,')
    print('permutation alignment vs direct enumeration, exact class preservation, v4 parity, selected loss, and frozen inputs.')


if __name__ == '__main__':
    main()
