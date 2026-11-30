import json
import sys
from pathlib import Path

import clip
import numpy as np
import torch

from audit_manifest import fingerprint
from encode_external import score


stage = sys.argv[1]
assert stage in ('target_fit','test')
config = json.loads(Path('config.json').read_text())
manifest = Path(stage+'.json')
panels = json.loads(manifest.read_text())
checkpoint = Path.home()/'.cache/clip/ViT-B-32.pt'
checksum = fingerprint(checkpoint)
model_name = 'ViT-B/32'
assert checksum == clip.clip._MODELS[model_name].split('/')[-2]
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
encoder, transform = clip.load(str(checkpoint),device='cuda')
print(model_name,torch.__version__,torch.cuda.get_device_name(),checksum,flush=True)
with torch.inference_mode():
    values = score(encoder,transform,'chest',panels['chest'],config)
payload = dict(model=model_name,stage=stage,design=json.dumps(config),weights_sha=checksum,
               manifest_sha=fingerprint(manifest),domains=np.asarray(['chest']))
payload.update({'chest_'+key: value for key,value in values.items()})
with (Path('b32')/(stage+'.npz')).open('xb') as handle:
    np.savez_compressed(handle,**payload)
