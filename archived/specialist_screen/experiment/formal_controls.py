import json
import sys
from pathlib import Path

import numpy as np

from evaluate_extension import paired_ci, save
from evaluate_external import chosen_risk, eval_policies, load, load_panel
from gbcf import data_panel, normalized_exp
from group_risk import sample_loss
from qualification import require_gate
from stratified import learn_profiles


def check(tag, selected):
    require_gate(selected)
    assert json.loads((Path(selected)/'formal_strength.json').read_text())['stronger_gate_passed']
    path = Path(tag)
    source = load(Path('reference/source_b32.npz') if tag == 'b32' else path/'source.npz')
    test = load(path/'test.npz')
    cfg, source_cfg = (json.loads(data[key].item()) for data,key in ((test,'design'),(source,'config')))
    groups = cfg['groups_per_class']
    panel, _ = load_panel(test,'chest',cfg,groups)
    bank = learn_profiles({key:load_panel(source,key,source_cfg,groups)[0] for key in ('plant','dota')})
    v4 = eval_policies(panel,[curve.argmin(1) for curve in chosen_risk(panel,bank)])
    base = data_panel(test,'chest',cfg)
    powers = np.asarray(cfg['temperature_powers'])
    exponent = powers[None,:,None,None]
    val_probs = normalized_exp(exponent*np.log(base['val_vis'][:,None]))
    selected_power = sample_loss(val_probs,base['val_y']).mean(-1).argmin(1)
    temp_probs = normalized_exp(np.log(base['query_vis'])*powers[selected_power,None,None])
    assert (temp_probs.argmax(-1)==base['query_vis'].argmax(-1)).all()
    identity = sample_loss(base['query_vis'],base['query_y'])
    temperature = sample_loss(temp_probs,base['query_y'])
    gain = paired_ci(np.stack([identity-v4,temperature-v4],axis=1),cfg,int(test['chest_queries_per_class']))
    report = dict(v4_brier=float(v4.mean()),identity_brier=float(identity.mean()),
                  temperature_brier=float(temperature.mean()),v4_gain=dict(zip(('identity','temperature'),gain)),
                  temperature_power_per_task=powers[selected_power].tolist())
    save(path/'formal_extra_controls.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    check(*sys.argv[1:])
