"""Check the selective-transport rule before running development."""

import json
from pathlib import Path

import numpy as np

from calibration_r09 import policy_grid
from evaluate_external import chosen_risk, eval_policies
from guard_r10 import fit_reference, predict, skill_gate
from stratified import unpack
from study_r10 import authorize, inputs


def main():
    cfg = json.loads(Path('config_r10.json').read_text())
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
    bank, legacy = fit_reference(reference, source_cfg, grid)
    result = predict(fake, domain, cfg, grid, bank, legacy)
    query_permutation = rng.permutation(len(fake['chest_target']))
    shuffled = dict(fake, chest_query_text=fake['chest_query_text'][query_permutation],
                    chest_query_cos=fake['chest_query_cos'][:, query_permutation],
                    chest_target=(fake['chest_target'][query_permutation] + 1) % cfg['ways'])
    second = predict(shuffled, domain, cfg, grid, bank, legacy)
    for name in result['choices']:
        np.testing.assert_array_equal(result['choices'][name], second['choices'][name])
    np.testing.assert_array_equal(result['v4_route'], second['v4_route'])
    assert np.all(~result['v4_route'] | result['mean_route'])
    frozen = unpack(fake, domain, cfg)
    expected = eval_policies(frozen, [curve.argmin(1) for curve in chosen_risk(frozen, legacy)])
    np.testing.assert_allclose(expected, result['outcomes']['v4'], atol=1e-12, rtol=0)
    route_loss = np.where(result['v4_route'][:, None], result['outcomes']['v4'], result['outcomes']['identity'])
    np.testing.assert_array_equal(route_loss, result['outcomes']['guarded_transport'])
    print('PASS zero and positive skill, delete-one stability, uniform fallback boundary, label independence,')
    print('probability sums, exact class preservation, v4 parity, selected loss, and frozen input checks.')


if __name__ == '__main__':
    main()
