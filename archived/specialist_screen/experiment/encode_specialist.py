import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from audit_manifest import fingerprint
from encode import collect, item_id
from evaluate_external import load
from specialist_models import make_encoder


def visual_scores(encoder, preprocess, panel, config):
    groups, classes, views = (config[key] for key in ('groups_per_class','ways','views_per_group'))
    queries = [entry for category in panel['query'] for entry in category]
    supports = [[entry for group in range(groups) for category in task for entry in category[group]]
                for task in panel['episodes']]
    features, mapping = collect(encoder,preprocess,queries+sum(supports,[]))
    query = features[[mapping[item_id(entry)] for entry in queries]]
    indices = torch.as_tensor([[mapping[item_id(entry)] for entry in task] for task in supports],device=features.device)
    support = features[indices]
    support_sc = (support @ support.transpose(-1,-2)).reshape(len(support),len(support[0]),groups,classes,views)
    query_sc = torch.einsum('qd,tsd->tqs',query,support).reshape(len(support),len(query),groups,classes,views)
    print('Visual inputs',len(features),'tasks',len(support),'query origins',len(query),flush=True)
    return support_sc.cpu().numpy(),query_sc.cpu().numpy()


def main(tag, stage):
    config = json.loads(Path('config.json').read_text())
    assert tag in config['candidate_order'] and stage in ('target_fit','fit','test')
    checkpoint = Path(tag+'.pt')
    checksum = fingerprint(checkpoint)
    receipt = json.loads(Path(tag+'.receipt.json').read_text())
    assert checksum == receipt['verified_sha256']
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    forward, preprocess = make_encoder(tag,checkpoint)
    print(config['display_names'][tag],torch.__version__,torch.cuda.get_device_name(),checksum,flush=True)
    if stage == 'fit':
        manifest, generic, output = Path('reference/fit.json'),Path('reference/source_b32.npz'),Path(tag)/'source.npz'
    else:
        name = stage+'.npz'
        manifest, generic, output = Path(stage+'.json'),Path('b32')/name,Path(tag)/name
    anchor = load(generic)
    assert anchor['manifest_sha'].item() == fingerprint(manifest)
    key = 'config' if stage == 'fit' else 'design'
    design = json.loads(anchor[key].item())
    values = dict(anchor,model=config['display_names'][tag],weights_sha=checksum,
                  text_anchor_model=anchor['model'].item(),text_anchor_sha=anchor['weights_sha'].item())
    with torch.inference_mode():
        for domain,panel in json.loads(manifest.read_text()).items():
            support, query = visual_scores(SimpleNamespace(encode_image=forward),preprocess,panel,design)
            assert support.shape == anchor[domain+'_support_cos'].shape and query.shape == anchor[domain+'_query_cos'].shape
            np.testing.assert_array_equal(panel['episode_seeds'],anchor[domain+'_episode_seeds'])
            np.testing.assert_array_equal(panel['classes'],anchor[domain+'_classes'])
            values[domain+'_support_cos'], values[domain+'_query_cos'] = support,query
    with output.open('xb') as handle:
        np.savez_compressed(handle,**values)


if __name__ == '__main__':
    main(*sys.argv[1:])
