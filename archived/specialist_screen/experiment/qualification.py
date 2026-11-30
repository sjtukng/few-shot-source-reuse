import json
import sys
from pathlib import Path

import numpy as np

from audit_manifest import fingerprint
from evaluate_extension import paired_ci, save
from evaluate_external import load
from gbcf import data_panel


def assess(stage, candidate):
    cfg = json.loads(Path('config.json').read_text())
    generic_path, clinical_path = (Path(tag)/(stage+'.npz') for tag in ('b32',candidate))
    baseline, clinical = (load(path) for path in (generic_path,clinical_path))
    manifest_sha = fingerprint(Path(stage+'.json'))
    for data in (baseline, clinical):
        assert data['stage'].item() == stage and data['manifest_sha'].item() == manifest_sha
        assert json.loads(data['design'].item()) == cfg
    for key in ('chest_target','chest_classes','chest_episode_seeds','chest_support_text','chest_query_text'):
        np.testing.assert_array_equal(baseline[key],clinical[key])
    heads = [data_panel(data,'chest',cfg)['query_vis'].argmax(-1) for data in (baseline,clinical)]
    labels = baseline['chest_target']
    b32, special = [(head == labels) for head in heads]
    count = int(baseline['chest_queries_per_class'])
    gain, = paired_ci(((special.astype(float)-b32)*100)[:,None,:],cfg,count)
    accuracy = float(100*special.mean())
    report = dict(stage=stage,candidate=candidate,manifest_sha=manifest_sha,
                  baseline_sha=fingerprint(generic_path),candidate_sha=fingerprint(clinical_path),
                  test_manifest_sha=fingerprint(Path('test.json')),
                  base_top1_pct=float(100*b32.mean()),candidate_top1_pct=accuracy,paired_gain_pp=gain,
                  per_class_top1_pct={str(name):[float(100*correct[:,labels==i].mean()) for correct in (b32,special)]
                                      for i,name in enumerate(baseline['chest_classes'])},
                  stronger_gate_passed=accuracy>=cfg['strong_top1_pct'] and gain['ci'][0]>=cfg['strong_gain_pp'])
    name = 'qualification' if stage == 'target_fit' else 'formal_strength'
    save(Path(candidate)/(name+'.json'),report)
    print(json.dumps(report,indent=2),flush=True)


def require_gate(candidate):
    receipt = json.loads((Path(candidate)/'qualification.json').read_text())
    assert receipt['stage'] == 'target_fit' and receipt['candidate'] == candidate and receipt['stronger_gate_passed']
    assert receipt['manifest_sha'] == fingerprint(Path('target_fit.json'))
    assert receipt['test_manifest_sha'] == fingerprint(Path('test.json'))
    assert receipt['baseline_sha'] == fingerprint(Path('b32/target_fit.npz'))
    assert receipt['candidate_sha'] == fingerprint(Path(candidate)/'target_fit.npz')


if __name__ == '__main__':
    stage, candidate = sys.argv[1:]
    if stage == 'authorize':
        require_gate(candidate)
    else:
        assert stage in ('target_fit','test')
        if stage == 'test':
            require_gate(candidate)
        assess(stage,candidate)
