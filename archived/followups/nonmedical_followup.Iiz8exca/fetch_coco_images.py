import binascii
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


ZIP_SIZE = 19_336_861_798
OFFICIAL = 'https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip'
MIRROR = ('https://hf-mirror.com/datasets/pcuenq/coco-2017-mirror/resolve/'
          '5200d2cffae8121713bec767b4693bdafc0eeb0b/train2017.zip')


def fetch(url, start, end):
    request = Request(url, headers={'Range': f'bytes={start}-{end - 1}'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end - 1}/{ZIP_SIZE}':
                    raise OSError(f'Unexpected train archive range {start}:{end}')
                payload = response.read(end - start + 1)
            if len(payload) != end - start:
                raise OSError(f'Incomplete train archive range {start}:{end}')
            return payload
        except OSError:
            if attempt == 2:
                raise


class ZipIndexReader:
    def __init__(self, url):
        self.url = url
        self.offset = 0

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, ZIP_SIZE)[whence] + offset
        if self.offset < 0:
            raise OSError('Invalid relative archive seek')
        return self.offset

    def tell(self):
        return self.offset

    def read(self, size=-1):
        start = self.offset
        end = ZIP_SIZE if size < 0 else min(ZIP_SIZE, start + size)
        if end <= start:
            return b''
        chunk = 2**20
        if end - start <= chunk:
            data = fetch(self.url, start, end)
        else:
            ranges = [(part, min(end, part + chunk)) for part in range(start, end, chunk)]
            with ThreadPoolExecutor(max_workers=12) as pool:
                data = b''.join(pool.map(lambda pair: fetch(self.url, *pair), ranges))
        self.offset = end
        return data


def member_records(url):
    with ZipFile(ZipIndexReader(url)) as archive:
        entries = sorted(archive.infolist(), key=lambda info: info.header_offset)
        ends = [entry.header_offset for entry in entries[1:]] + [archive.start_dir]
    return {entry.filename: (entry, end) for entry, end in zip(entries, ends)}


def validate(data, expected):
    assert len(data) == expected.file_size
    assert binascii.crc32(data) & 0xffffffff == expected.CRC


def receive(destination, expected, mirrored, end):
    if destination.exists():
        validate(destination.read_bytes(), expected)
        return
    record = fetch(MIRROR, mirrored.header_offset, end)
    assert record[:4] == b'PK\x03\x04'
    name_len, extra_len = struct.unpack_from('<HH', record, 26)
    assert record[30:30 + name_len].decode('ascii') == mirrored.filename
    start = 30 + name_len + extra_len
    payload = record[start:start + mirrored.compress_size]
    assert len(payload) == mirrored.compress_size
    if mirrored.compress_type == ZIP_DEFLATED:
        data = zlib.decompress(payload, -15)
    else:
        assert mirrored.compress_type == ZIP_STORED
        data = payload
    validate(data, expected)
    with destination.open('xb') as handle:
        handle.write(data)


def main():
    names = sorted(json.loads(Path('image_sizes.json').read_text()))
    local = Path('assets/coco')
    local.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        official, mirror = pool.map(member_records, (OFFICIAL, MIRROR))
    inputs, checks = [], {}
    for name in names:
        member = 'train2017/' + name
        expected, _ = official[member]
        mirrored, end = mirror[member]
        assert (expected.CRC, expected.file_size) == (mirrored.CRC, mirrored.file_size), member
        inputs.append((local / name, expected, mirrored, end))
        checks[name] = [expected.CRC, expected.file_size]
    print('All selected photos agreed with the official ZIP index:', len(inputs), flush=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        active = [pool.submit(receive, *args) for args in inputs]
        for count, copied in enumerate(as_completed(active), 1):
            copied.result()
            if count % 200 == 0 or count == len(active):
                print(f'{count}/{len(active)} originals matched official CRC and byte count', flush=True)
    with Path('official_image_crc.json').open('x', encoding='utf-8') as handle:
        json.dump(checks, handle, separators=(',', ':'))


if __name__ == '__main__':
    main()
