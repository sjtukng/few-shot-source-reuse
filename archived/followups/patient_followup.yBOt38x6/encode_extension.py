import hashlib
import json
import sys
from pathlib import Path

import clip
import numpy as np
import torch

import encode
from audit_manifest import fingerprint
from encode_external import score
from prepare import ROOT


def write_scores(destination, results, panel, scorer):
    for domain, entries in panel.items():
        results.update({domain + '_' + key: value for key, value in scorer(domain, entries).items()})
    with destination.open('xb') as output:
        np.savez_compressed(output, **results)


def main(model_name, output):
    design = json.loads(Path('config.json').read_text())
    assert model_name in design['models']
    weights = Path.home() / '.cache/clip' / (model_name.replace('/', '-') + '.pt')
    weights_sha = fingerprint(weights)
    # OpenAI CLIP publishes each expected SHA-256 in its checkpoint URL.
    assert weights_sha == clip.clip._MODELS[model_name].split('/')[-2]
    print(model_name, torch.__version__, torch.cuda.get_device_name(), weights_sha, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, preprocess = clip.load(str(weights), device='cuda')
    with torch.no_grad():
        if model_name == 'ViT-L/14':
            source_cfg = json.loads(Path('reference/protocol.json').read_text())
            content = Path('reference/fit.json').read_bytes()
            meta = dict(model=model_name, stage='fit', config=json.dumps(source_cfg), weights_sha=weights_sha,
                        manifest_sha=hashlib.sha256(content).hexdigest())
            write_scores(output / 'source.npz', meta, json.loads(content),
                         lambda domain, panel: encode.evaluate(model, preprocess, domain, panel, source_cfg))
        for stage in ('target_fit', 'test'):
            content = Path(stage + '.json').read_bytes()
            panels = json.loads(content)
            encode.ROOT = Path('assets') if list(panels) == ['coco'] else ROOT
            meta = dict(model=model_name, stage=stage, design=json.dumps(design), weights_sha=weights_sha,
                        manifest_sha=hashlib.sha256(content).hexdigest(), domains=np.asarray(list(panels)))
            write_scores(output / (stage + '.npz'), meta, panels,
                         lambda domain, panel: score(model, preprocess, domain, panel, design))


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
