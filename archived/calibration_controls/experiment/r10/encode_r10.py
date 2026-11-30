"""Encode the single frozen R10 formal split after authorization."""

import json
import sys
from pathlib import Path

import clip
import numpy as np
import torch

from audit_manifest import fingerprint
from encode_external import score
from study_r10 import authorize


def main(tag):
    cfg = json.loads(Path('config_r10.json').read_text())
    chosen = authorize(cfg)
    name = cfg['models'][tag]
    weights = Path.home() / '.cache/clip' / (name.replace('/', '-') + '.pt')
    digest = fingerprint(weights)
    assert digest == clip.clip._MODELS[name].split('/')[-2]
    manifest = Path('test.json')
    panels = json.loads(manifest.read_text())
    assert list(panels) == cfg['domains']
    receipt = dict(model=name, stage='test', design=json.dumps(cfg), weights_sha=digest,
                   manifest_sha=fingerprint(manifest), domains=np.asarray(list(panels)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(name, torch.__version__, torch.cuda.get_device_name(), digest, 'qualified candidate', chosen, flush=True)
    model, preprocess = clip.load(str(weights), device='cuda')
    with torch.no_grad():
        for domain, panel in panels.items():
            data = score(model, preprocess, domain, panel, cfg)
            receipt.update({domain + '_' + key: value for key, value in data.items()})
    with (Path(tag) / 'test.npz').open('xb') as output:
        np.savez_compressed(output, **receipt)


if __name__ == '__main__':
    main(sys.argv[1])
