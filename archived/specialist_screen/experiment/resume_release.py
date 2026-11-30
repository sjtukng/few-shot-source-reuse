import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests

from fetch_release_ranges import part


def run(tag):
    expected = {'mimic':28381970,'padchest':28381804}[tag]
    directory = Path('range_weights')
    pending = directory/(tag+'.part')
    final = directory/(tag+'.pt')
    assert not final.exists() and pending.exists()
    registry = 'https://api.github.com/repos/mlmed/torchxrayvision/releases/tags/v1'
    release = requests.get(registry,timeout=(8,16))
    release.raise_for_status()
    prefix = {'mimic':'mimic_nb-densenet121-','padchest':'pc-densenet121-'}[tag]
    asset = next(entry for entry in release.json()['assets'] if entry['name'].startswith(prefix))
    if tag == 'mimic':
        assert asset['id'] == 18622072
    assert asset['size'] == expected
    uri = asset['url']+'?download=1&resume='+str(int(time.time()))
    with requests.get(uri,headers={'Accept':'application/octet-stream'},stream=True,allow_redirects=False,timeout=(8,16)) as redirect:
        assert redirect.is_redirect, redirect.status_code
        url = redirect.headers['Location']
    endpoint = urlparse(url)
    assert endpoint.scheme == 'https' and endpoint.hostname in ('release-assets.githubusercontent.com','objects.githubusercontent.com')
    block = 2**19
    with pending.open('r+b') as file:
        actual = pending.stat().st_size
        todo = []
        for start in range(0,expected,block):
            end = min(start+block,expected)
            if end > actual or os.lseek(file.fileno(),start,os.SEEK_HOLE) < end:
                todo.append((start,end))
        print(tag,'ranges remaining',len(todo),'of',len(range(0,expected,block)),flush=True)
        with ThreadPoolExecutor(max_workers=12) as pool:
            tasks = [pool.submit(part,url,start,end,expected) for start,end in todo]
            for task in as_completed(tasks):
                offset, payload, _ = task.result()
                file.seek(offset)
                file.write(payload)
                file.flush()
        file.seek(0)
        content = file.read()
    assert len(content) == expected and (content[:2] == b'PK' or content[:1] == bytes([128]))
    prefix_sample = Path(tag+'.release-api.part').read_bytes()[:32768]
    assert len(prefix_sample) == 32768 and prefix_sample == content[:32768]
    sha = hashlib.sha256(content).hexdigest()
    assert not asset.get('digest') or asset['digest'] == 'sha256:'+sha
    pending.rename(final)
    meta = {key: asset.get(key) for key in ('id','name','url','browser_download_url','size','digest')}
    meta.update(verified_sha256=sha,route='official byte ranges and checked resume',resumed_ranges=len(todo))
    with (directory/(tag+'.receipt.json')).open('x') as report:
        json.dump(meta,report,indent=2)
    print(tag,'verified official asset',asset['id'],sha,flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
