import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests


def part(url, start, end, total):
    for attempt in range(3):
        try:
            with requests.get(url,headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity'},timeout=(8,30)) as response:
                if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end-1}/{total}':
                    raise OSError(f'Range response status {response.status_code} at {start}')
                if len(response.content) != end-start:
                    raise OSError(f'Incomplete range at {start}')
                return start,response.content,response.headers.get('ETag')
        except (requests.RequestException,OSError):
            if attempt == 2:
                raise OSError(f'Official range failed at {start}') from None


def main(tag):
    prefixes = {'mimic':'mimic_nb-densenet121-','padchest':'pc-densenet121-'}
    endpoint = 'https://api.github.com/repos/mlmed/torchxrayvision/releases/tags/v1'
    release = requests.get(endpoint,timeout=(8,16))
    release.raise_for_status()
    asset = next(item for item in release.json()['assets'] if item['name'].startswith(prefixes[tag]))
    size = asset['size']
    assert 20_000_000 < size < 40_000_000
    with requests.get(asset['url']+'?download=1&at='+str(int(time.time())),headers={'Accept':'application/octet-stream'},
                      stream=True,allow_redirects=False,timeout=(8,16)) as response:
        assert response.is_redirect, response.status_code
        location = response.headers['Location']
    target = urlparse(location)
    assert target.scheme == 'https' and target.hostname in ('release-assets.githubusercontent.com','objects.githubusercontent.com')
    output = Path('range_weights')
    output.mkdir(exist_ok=True)
    pending = output/(tag+'.part')
    with pending.open('xb+') as handle, ThreadPoolExecutor(max_workers=16) as jobs:
        block = 2**19
        pending_jobs = [jobs.submit(part,location,start,min(start+block,size),size) for start in range(0,size,block)]
        received, etags = 0,set()
        for future in as_completed(pending_jobs):
            start,content,etag = future.result()
            handle.seek(start)
            handle.write(content)
            etags.add(etag)
            received += len(content)
            if received//block % 12 == 0 or received == size:
                print(tag,received,'/',size,flush=True)
        assert received == size and len(etags) == 1
        handle.seek(0)
        data = handle.read()
    assert len(data) == size and (data[:2] == b'PK' or data[:1] == bytes([128]))
    sha = hashlib.sha256(data).hexdigest()
    assert not asset['digest'] or asset['digest'] == 'sha256:'+sha
    dest = output/(tag+'.pt')
    assert not dest.exists()
    pending.rename(dest)
    receipt = {key: asset.get(key) for key in ('name','id','url','browser_download_url','size','digest')}
    receipt.update(verified_sha256=sha,cdn_etag=next(iter(etags)),route='official release API byte ranges')
    with (output/(tag+'.receipt.json')).open('x') as handle:
        json.dump(receipt,handle,indent=2)
    print(tag,'verified official asset',asset['id'],sha,flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
