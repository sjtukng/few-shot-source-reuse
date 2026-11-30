import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen


URL = ('https://hf-mirror.com/datasets/pcuenq/coco-2017-mirror/resolve/'
       '5200d2cffae8121713bec767b4693bdafc0eeb0b/annotations_trainval2017.zip')
ARCHIVE = Path('annotations_trainval2017.zip')
SIZE = 252_907_541
CHUNK = 2**21
MD5 = 'f4bbac642086de4f52a3fdda2de5fa2c'


def get(start):
    end = min(SIZE, start + CHUNK) - 1
    request = Request(URL, headers={'Range': f'bytes={start}-{end}'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
                    raise OSError(f'Invalid range response for bytes {start}-{end}')
                payload = response.read(end - start + 2)
            if len(payload) != end - start + 1:
                raise OSError(f'Incomplete range at {start}: {len(payload)} bytes')
            return start, payload
        except OSError:
            if attempt == 2:
                raise


def main():
    pending = ARCHIVE.with_suffix('.parallel-part')
    assert not ARCHIVE.exists()
    with pending.open('xb+') as handle, ThreadPoolExecutor(max_workers=12) as pool:
        completed = 0
        jobs = [pool.submit(get, start) for start in range(0, SIZE, CHUNK)]
        for future in as_completed(jobs):
            position, block = future.result()
            handle.seek(position)
            handle.write(block)
            completed += len(block)
            if completed // CHUNK % 12 == 0 or completed == SIZE:
                print(f'{completed}/{SIZE} annotation ZIP bytes received', flush=True)
        handle.seek(0)
        md5 = hashlib.md5()
        sha = hashlib.sha256()
        for block in iter(lambda: handle.read(2**20), b''):
            md5.update(block)
            sha.update(block)
    assert completed == SIZE and md5.hexdigest() == MD5
    assert not ARCHIVE.exists()
    pending.rename(ARCHIVE)
    with Path('annotation.sha').open('x', encoding='utf-8') as receipt:
        receipt.write(f'{sha.hexdigest()}  {ARCHIVE}\n')
    print('Full COCO archive matched the published MD5.', flush=True)


if __name__ == '__main__':
    main()
