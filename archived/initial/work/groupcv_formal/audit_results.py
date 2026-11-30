import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from evaluate_external import chosen_risk, learn_profiles, load, load_panel
from gbcf import data_panel
from group_risk import POLICIES


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direct_risk(base, panel, indices):
    losses = []
    for task, rows in enumerate(base['query_vis']):
        for query, (p, label) in enumerate(zip(rows,base['query_y'])):
            bin_id = int(panel['parts'][1]['test_mask'][task,query])
            power, smooth = POLICIES[indices[bin_id][task]]
            adjusted = p**power
            calibrated = (1-smooth)*adjusted/np.sum(adjusted) + smooth/len(p)
            assert calibrated.argmax() == p.argmax()
            losses.append(1+np.dot(calibrated,calibrated)-2*calibrated[label])
    return float(np.mean(losses))


def main(root):
    for name in ('b32','rn50'):
        stage = root/(name+'_01')
        result = json.loads((stage/'formal.json').read_text())
        raw = load(stage/'test.npz')
        source = load(root/('source_'+name+'.npz'))
        assert (stage/'exit.txt').read_text().strip()=='0'
        assert str(raw['manifest_sha'].item()) == result['test_manifest'] == checksum(root/'test.json')
        assert load(stage/'target_fit.npz')['manifest_sha'].item() == result['target_fit_manifest'] == checksum(root/'target_fit.json')
        source_cfg = json.loads(source['config'].item())
        target_cfg = json.loads(raw['design'].item())
        source_profiles = learn_profiles({domain:load_panel(source,domain,source_cfg,4)[0] for domain in ('plant','dota')})
        for domain in raw['domains']:
            base = data_panel(raw,domain,target_cfg)
            panel, _ = load_panel(raw,domain,target_cfg,4)
            choice = np.array([risk.argmin(1) for risk in chosen_risk(panel,source_profiles)])
            logged = result['formal']['domains'][domain]
            np.testing.assert_array_equal(choice,np.array(logged['policies']['transport']))
            replacement = dict(raw)
            replacement[domain+'_target'] = raw[domain+'_target'][::-1]
            replacement[domain+'_query_cos'] = raw[domain+'_query_cos'][:,::-1]
            revised, _ = load_panel(replacement,domain,target_cfg,4)
            np.testing.assert_array_equal(choice,np.array([risk.argmin(1) for risk in chosen_risk(revised,source_profiles)]))
            for calib in ('transport','ordinary_strata','source_fixed','target_fixed','target_transport'):
                np.testing.assert_allclose(direct_risk(base,panel,logged['policies'][calib]),logged['brier'][calib],atol=1e-12)
            print(result['model'],domain, 'independent Brier audit and query-perturbation check passed')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
