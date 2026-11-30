import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fetch_release_ranges import part


revision = '692f09e9be1bfe5fdd5f3efdd0e1eca7d2c10b23'
publisher = 'microsoft/BiomedVLP-BioViL-T'
url = f'https://hf-mirror.com/{publisher}/resolve/{revision}/biovil_t_image_model_proj_size_128.pt'
expected = 'b2399d73dc2a68b9f3a1950e864ae0ecd24093fb07aa459d7e65807ebdc0fb77'
size = 109745561
initial = Path('biovil.pt.part')
pending = Path('biovil.resume.part')
start = initial.stat().st_size
assert 0 < start < size and not Path('biovil.pt').exists()
with pending.open('xb+') as target, initial.open('rb') as source:
    shutil.copyfileobj(source,target)
    with ThreadPoolExecutor(max_workers=12) as pool:
        step = 2**21
        ranges = [pool.submit(part,url,i,min(i+step,size),size) for i in range(start,size,step)]
        received = start
        for result in as_completed(ranges):
            offset,content,_ = result.result()
            target.seek(offset)
            target.write(content)
            received += len(content)
            print('BioViL-T bytes',received,'/',size,flush=True)
    target.seek(0)
    checksum = hashlib.sha256(target.read()).hexdigest()
assert received == size and checksum == expected
pending.rename(Path('biovil.pt'))
Path('biovil.receipt.json').write_text(json.dumps(dict(verified_sha256=checksum,revision=revision,publisher=publisher,
                                                     route='verified mirror initial download and byte ranges'),indent=2))
print('Confirmed upstream SHA-256',checksum,flush=True)
