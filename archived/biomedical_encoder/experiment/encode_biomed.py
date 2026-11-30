import json
from pathlib import Path

import numpy as np
import torch
from open_clip.model import CLIPVisionCfg, _build_vision_tower
from open_clip.transform import image_transform

from audit_manifest import fingerprint
from encode import collect, item_id
from evaluate_external import load


class ImageEncoder:
    def __init__(self, vision):
        self.encode_image = vision


def score(encoder, preprocess, panel, config, baseline, domain):
    groups, classes, views = (config[k] for k in ('groups_per_class','ways','views_per_group'))
    queries = [entry for label in panel['query'] for entry in label]
    supports = [[entry for group in range(groups) for label in task for entry in label[group]]
                for task in panel['episodes']]
    features, mapping = collect(encoder, preprocess, queries + sum(supports,[]))
    query = features[[mapping[item_id(entry)] for entry in queries]]
    indices = torch.as_tensor([[mapping[item_id(entry)] for entry in task] for task in supports],device=features.device)
    support = features[indices]
    support_sc = (support @ support.transpose(-1,-2)).reshape(len(support),len(support[0]),groups,classes,views)
    query_sc = torch.einsum('qd,tsd->tqs',query,support).reshape(len(support),len(query),groups,classes,views)
    np.testing.assert_array_equal(panel['episode_seeds'],baseline[domain+'_episode_seeds'])
    np.testing.assert_array_equal(panel['classes'],baseline[domain+'_classes'])
    assert support_sc.shape == baseline[domain+'_support_cos'].shape
    assert query_sc.shape == baseline[domain+'_query_cos'].shape
    print(domain,'visual inputs',len(features),'tasks',len(support),'query origins',len(query),flush=True)
    return support_sc.cpu().numpy(),query_sc.cpu().numpy()


def encode_stage(encoder, preprocess, baseline_path, manifest_path, destination, checksum):
    baseline = load(baseline_path)
    assert baseline['manifest_sha'].item() == fingerprint(manifest_path)
    key = 'config' if baseline['stage'].item() == 'fit' else 'design'
    config = json.loads(baseline[key].item())
    manifest = json.loads(manifest_path.read_text())
    output = dict(baseline,model='BiomedCLIP visual',weights_sha=checksum,
                  text_anchor_model=baseline['model'].item(),text_anchor_sha=baseline['weights_sha'].item())
    for domain,panel in manifest.items():
        support,query = score(encoder,preprocess,panel,config,baseline,domain)
        output[domain+'_support_cos'] = support
        output[domain+'_query_cos'] = query
    with destination.open('xb') as handle:
        np.savez_compressed(handle,**output)


def main():
    plan = json.loads(Path('config.json').read_text())
    config = json.loads(Path('open_clip_config.json').read_text())
    checkpoint = Path('open_clip_pytorch_model.bin')
    checksum = fingerprint(checkpoint)
    assert checksum == plan['biomed_clip_sha256']
    architecture = config['model_cfg']
    vision = _build_vision_tower(architecture['embed_dim'],CLIPVisionCfg(**architecture['vision_cfg']))
    checkpoint_state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    state = checkpoint_state.get('state_dict',checkpoint_state)
    named = {key.removeprefix('module.'): value for key,value in state.items()}
    visual_state = {key[len('visual.'):]:value for key,value in named.items() if key.startswith('visual.')}
    vision.load_state_dict(visual_state,strict=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = ImageEncoder(vision.eval().cuda())
    preprocess = image_transform(architecture['vision_cfg']['image_size'],is_train=False,
                                 **config['preprocess_cfg'])
    print('BiomedCLIP visual',torch.__version__,torch.cuda.get_device_name(),checksum,
          'strict visual tensors:',len(visual_state),flush=True)
    with torch.inference_mode():
        encode_stage(encoder,preprocess,Path('reference/source_b32.npz'),Path('reference/fit.json'),
                     Path('biomed/source.npz'),checksum)
        for stage in ('target_fit','test'):
            encode_stage(encoder,preprocess,Path('b32')/(stage+'.npz'),Path(stage+'.json'),
                         Path('biomed')/(stage+'.npz'),checksum)


if __name__ == '__main__':
    main()
