import hashlib
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen


model = 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
revision = json.loads(Path('config.json').read_text())['biomed_clip_revision']
mirror = 'https://hf-mirror.com/'
with urlopen(f'{mirror}api/models/{model}/tree/{revision}',timeout=15) as response:
    entries = json.load(response)
entry, = [item for item in entries if item['path'] == 'open_clip_config.json']

for url in (f'{mirror}{model}/raw/{revision}/open_clip_config.json',
            f'{mirror}{model}/resolve/main/open_clip_config.json'):
    result = subprocess.run(['curl','-fsSL','--max-time','15',url],capture_output=True)
    if result.returncode != 0:
        continue
    content = result.stdout
    sha1 = hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()
    if len(content) == entry['size'] and sha1 == entry['oid']:
        with Path('open_clip_config.json').open('xb') as handle:
            handle.write(content)
        print('Config matches Git blob',sha1,flush=True)
        break
else:
    raise RuntimeError('Could not retrieve the pinned model configuration')
