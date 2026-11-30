import hashlib
import io
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

from audit_manifest import fingerprint, query_records, support_records
from inventory import groups, panels, task_panel
from prepare import ROOT


DOMAIN = 'coco'
ARCHIVE = Path('annotations_trainval2017.zip')
CACHE = ROOT / 'COCO2017_K'
ORIGINALS = Path('assets/coco')
STAGES = ('target_fit', 'test')
ARCHIVE_MD5 = 'f4bbac642086de4f52a3fdda2de5fa2c'
IMAGE_URL = 'https://s3.amazonaws.com/images.cocodataset.org/train2017/'


def write_json(name, value):
    with Path(name).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, separators=(',', ':'))


def crop_box(mark, image):
    x, y, width, height = mark['bbox']
    limit_x, limit_y = image['width'], image['height']
    side = min(1.12 * max(width, height), limit_x, limit_y)
    half = side / 2
    cx = min(max(x + width / 2, half), limit_x - half)
    cy = min(max(y + height / 2, half), limit_y - half)
    return [max(0, math.floor(cx - half)), max(0, math.floor(cy - half)),
            min(limit_x, math.ceil(cx + half)), min(limit_y, math.ceil(cy + half))]


def nonoverlap(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def audit_manifests(manifests):
    seen, files = set(), {}
    for stage, panel in manifests.items():
        supported, queried = groups(panel)
        assert seen.isdisjoint(supported | queried)
        seen.update(supported | queried)
        for episode in panel['episodes']:
            pairs = [pair for category in episode for pair in category]
            assert len({pair[0][2] for pair in pairs}) == len(pairs)
            for a, b in pairs:
                assert a[0] == b[0] and a[2] == b[2] and nonoverlap(a[1], b[1])
        for role, items in [('query', query_records(panel)), ('support', support_records(panel))]:
            for name, box, origin in items:
                prefix, image_id = origin.split(':', 1)
                assert prefix == 'image' and name == f'coco/{int(image_id):012d}.jpg'
                assert 0 <= box[0] < box[2] and 0 <= box[1] < box[3]
                assert files.setdefault(Path(name).name, (stage, role, origin)) == (stage, role, origin)
        print(stage, 'support origins', len(supported), 'query origins', len(queried), flush=True)
    return files


def prepare():
    config = json.loads(Path('config.json').read_text())
    md5 = hashlib.md5()
    with ARCHIVE.open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            md5.update(block)
    assert md5.hexdigest() == ARCHIVE_MD5
    with ZipFile(ARCHIVE) as source, source.open('annotations/instances_train2017.json') as handle:
        annotations = json.load(handle)
    images = {row['id']: row for row in annotations['images']}
    names = {row['id']: row['name'] for row in annotations['categories']}
    val = json.loads((CACHE / 'annotations/instances_val2017.json').read_text())
    assert len(images) == 118287 and len(names) == 80
    assert set(images).isdisjoint(image['id'] for image in val['images'])
    print('Official COCO annotations MD5 matched. All train IDs disjoint from val.', flush=True)
    candidates = defaultdict(lambda: defaultdict(list))
    for mark in annotations['annotations']:
        if mark['iscrowd'] or min(mark['bbox'][2:]) < 48:
            continue
        image = images[mark['image_id']]
        group = f"image:{image['id']}"
        record = ['coco/' + image['file_name'], crop_box(mark, image), group]
        candidates[names[mark['category_id']]][group].append(record)
    parts, _ = panels(DOMAIN, candidates, config)
    for part in parts.values():
        for label, origins in part['support'].items():
            selected = {}
            for group, views in origins.items():
                views = sorted(views)
                random.Random(f"{config['metadata_seed']}:{label}:{group}").shuffle(views)
                for a, b in itertools.combinations(views, 2):
                    if nonoverlap(a[1], b[1]):
                        selected[group] = [a, b]
                        break
            part['support'][label] = selected
    counts = {label: {stage: {role: len(parts[stage][role][label]) for role in ('support', 'query')}
                      for stage in STAGES} for label in sorted(candidates)}
    write_json('eligible_counts.json', counts)
    for quota in config['query_ladder']:
        ordered = sorted(counts, key=lambda label: (-min(counts[label][stage]['support'] for stage in STAGES), label))
        eligible = [label for label in ordered if all(counts[label][stage]['support'] >= config['min_repeat_groups']
                                                     and counts[label][stage]['query'] >= quota for stage in STAGES)]
        for classes in itertools.combinations(eligible[:10], config['ways']):
            try:
                found = {stage: task_panel(list(classes), parts[stage], quota, config, stage, config['panel_seed'] + i)
                         for i, stage in enumerate(STAGES)}
            except AssertionError:
                continue
            files = audit_manifests(found)
            selected_images = {image['file_name']: [image['width'], image['height']] for image in images.values()
                               if image['file_name'] in files}
            assert set(files) == set(selected_images)
            for stage, panel in found.items():
                write_json(stage + '.json', {DOMAIN: panel})
            write_json('image_sizes.json', selected_images)
            print('Selected classes', classes, 'queries per class', quota, 'distinct photos', len(files), flush=True)
            return
    raise RuntimeError('No annotation-only panel met the predeclared quota')


def fetch_image(item):
    name, expected_size = item
    destination = ORIGINALS / name
    for attempt in range(3):
        try:
            if destination.exists():
                data = destination.read_bytes()
            else:
                with urlopen(IMAGE_URL + name, timeout=25) as source:
                    data = source.read(5_000_001)
            if len(data) > 5_000_000:
                raise ValueError(f'COCO image exceeds bound: {name}')
            with Image.open(io.BytesIO(data)) as image:
                assert image.format == 'JPEG' and tuple(expected_size) == image.size, name
                image.load()
            if not destination.exists():
                with destination.open('xb') as handle:
                    handle.write(data)
            return name, hashlib.sha256(data).hexdigest()
        except OSError:
            if attempt == 2:
                raise


def fetch_and_audit():
    manifests = {stage: json.loads(Path(stage + '.json').read_text())[DOMAIN] for stage in STAGES}
    files = audit_manifests(manifests)
    sizes = json.loads(Path('image_sizes.json').read_text())
    assert set(files) == set(sizes)
    val = json.loads((CACHE / 'annotations/instances_val2017.json').read_text())
    val_paths = [CACHE / 'val2017' / image['file_name'] for image in val['images']]
    assert len(val_paths) == 5000 and all(path.is_file() for path in val_paths)
    ORIGINALS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        hashes = dict(pool.map(fetch_image, sorted(sizes.items())))
        val_hashes = set(pool.map(fingerprint, val_paths))
    assert len(set(hashes.values())) == len(files), 'Duplicate COCO train originals'
    assert set(hashes.values()).isdisjoint(val_hashes), 'COCO train/val byte overlap'
    write_json('image_hashes.json', hashes)
    print('Verified JPEG metadata and exact-source separation for', len(files), 'new photos and', len(val_paths), 'val photos', flush=True)


if __name__ == '__main__':
    {'prepare': prepare, 'fetch': fetch_and_audit}[sys.argv[1]]()
