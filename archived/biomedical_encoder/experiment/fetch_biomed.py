import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen


def fetch_part(url, start, end, size):
    request = Request(url, headers={'Range': f'bytes={start}-{end-1}'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                assert response.status == 206
                assert response.headers['Content-Range'] == f'bytes {start}-{end-1}/{size}'
                payload = response.read(end-start+1)
            if len(payload) != end-start:
                raise OSError(f'Incomplete checkpoint range at {start}')
            return start, payload
        except OSError:
            if attempt == 2:
                raise


def main():
    config = json.loads(Path('config.json').read_text())
    revision = config['biomed_clip_revision']
    size = config['biomed_clip_bytes']
    url = f'https://hf-mirror.com/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/resolve/{revision}/'
    destination = Path('open_clip_pytorch_model.bin')
    pending = destination.with_suffix('.part')
    assert not destination.exists()
    with pending.open('xb+') as handle, ThreadPoolExecutor(max_workers=12) as pool:
        block = 2**22
        completed = 0
        requests = [pool.submit(fetch_part, url+destination.name, start, min(start+block,size),size)
                    for start in range(0,size,block)]
        for request in as_completed(requests):
            start, payload = request.result()
            handle.seek(start)
            handle.write(payload)
            completed += len(payload)
            if completed // block % 18 == 0 or completed == size:
                print(f'{completed}/{size} checkpoint bytes', flush=True)
        handle.seek(0)
        digest = hashlib.sha256()
        for content in iter(lambda: handle.read(2**20),b''):
            digest.update(content)
    assert completed == size and digest.hexdigest() == config['biomed_clip_sha256']
    pending.rename(destination)
    with urlopen(url+'open_clip_config.json',timeout=20) as response, Path('open_clip_config.json').open('xb') as handle:
        handle.write(response.read(65537))
    print('Verified upstream checkpoint SHA-256:',digest.hexdigest(),flush=True)


if __name__ == '__main__':
    main()
