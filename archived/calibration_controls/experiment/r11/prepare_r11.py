"""Prepare the fresh formal panels using public metadata and exact file hashes."""

import hashlib
import itertools
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from audit_manifest import fingerprint, query_records, support_records
from inventory import chest, groups, task_panel
from prepare import ROOT, match_groups
from prepare_coco import ARCHIVE_MD5, crop_box, nonoverlap


PRIOR_DIRS = ('formal.ucpMSrdC', 'patient_followup.yBOt38x6', 'medical_encoder_followup.vSKWuOb8',
              'chest_strength_gate.Ruxs3C5p', 'nonmedical_followup.Iiz8exca')
PROTECTED = [Path('..') / run for run in ('r09_group_budget_calibration.DWuFBJly', 'r10_selective_transport.BIqymis1')]


def prior_records():
    previous = defaultdict(list)
    for run in PRIOR_DIRS:
        for stage in ('target_fit', 'test'):
            panels = json.loads((Path('..') / run / (stage + '.json')).read_text())
            for domain, panel in panels.items():
                previous[domain].extend(support_records(panel) + query_records(panel))
    for run in PROTECTED:
        for domain, panel in json.loads((run / 'test.json').read_text()).items():
            previous[domain].extend(support_records(panel) + query_records(panel))
    return previous


def coco_pool(classes):
    directory = ROOT / 'COCO2017_K'
    archive = Path('..') / PRIOR_DIRS[-1] / 'annotations_trainval2017.zip'
    checksum = hashlib.md5()
    with archive.open('rb') as source:
        for block in iter(lambda: source.read(2 ** 20), b''):
            checksum.update(block)
    assert checksum.hexdigest() == ARCHIVE_MD5
    with ZipFile(archive) as bundle, bundle.open('annotations/instances_val2017.json') as labels:
        annotation = json.load(labels)
    images = {entry['id']: entry for entry in annotation['images']}
    names = {entry['id']: entry['name'] for entry in annotation['categories']}
    assert len(images) == 5000 and len(names) == 80
    result = defaultdict(lambda: defaultdict(list))
    for mark in annotation['annotations']:
        label = names[mark['category_id']]
        if label not in classes or mark['iscrowd'] or min(mark['bbox'][2:]) < 48:
            continue
        image = images[mark['image_id']]
        path = directory / 'val2017' / image['file_name']
        assert path.is_file(), path
        origin = 'image:' + str(image['id'])
        record = [path.relative_to(ROOT).as_posix(), crop_box(mark, image), origin]
        result[label][origin].append(record)
    return result


def photo_support(views, seed):
    ordered = sorted(views)
    random.Random(seed).shuffle(ordered)
    for first, second in itertools.combinations(ordered, 2):
        if nonoverlap(first[1], second[1]):
            return [first, second]
    return None


def build_panel(pool, labels, excluded, config, domain):
    remaining = {name: {origin: views for origin, views in pool[name].items() if origin not in excluded}
                 for name in labels}
    repeated = {}
    for name, origins in remaining.items():
        repeated[name] = {}
        for origin, views in origins.items():
            if len(views) < 2:
                continue
            pair = views if domain == 'chest' else photo_support(views, f"{config['metadata_seed']}:{name}:{origin}")
            if pair:
                repeated[name][origin] = pair
    support = match_groups(labels, repeated, config['support_pool_per_class'], random.Random(config['metadata_seed']))
    support_ids = set(itertools.chain.from_iterable(support.values()))
    distinct = {name: {origin: views for origin, views in remaining[name].items() if origin not in support_ids}
                for name in labels}
    queries = match_groups(labels, distinct, config['queries_per_class'], random.Random(config['panel_seed']))
    selected = {'support': {name: {origin: repeated[name][origin] for origin in support[name]} for name in labels},
                'query': {name: {origin: distinct[name][origin] for origin in queries[name]} for name in labels}}
    return task_panel(labels, selected, config['queries_per_class'], config, 'test', config['panel_seed'])


def audit_panel(pool, excluded, old_hashes, config, domain):
    rejected = set()
    for _ in range(10):
        panel = build_panel(pool, config['formal_classes'][domain], excluded | rejected, config, domain)
        support, query = groups(panel)
        assert len(support) == config['ways'] * config['support_pool_per_class']
        assert len(query) == 240 and excluded.isdisjoint(support | query)
        if domain == 'coco':
            for task in panel['episodes']:
                for category in task:
                    for a, b in category:
                        assert a[0] == b[0] and a[2] == b[2] and nonoverlap(a[1], b[1])
        paths, digest_owners, result, duplicates = {}, {}, {}, set()
        for name, _, origin in support_records(panel) + query_records(panel):
            assert paths.setdefault(name, origin) == origin
        with ThreadPoolExecutor(max_workers=8) as workers:
            hashes = workers.map(fingerprint, (ROOT / name for name in paths))
            for (name, origin), digest in zip(paths.items(), hashes):
                if digest in old_hashes:
                    duplicates.add(origin)
                if digest in digest_owners:
                    duplicates.update((origin, digest_owners[digest]))
                digest_owners[digest] = origin
                result[name] = [origin, digest]
        if not duplicates:
            print(domain, 'excluded prior origins', len(excluded), 'new support/query', len(support), len(query),
                  'unique original files', len(result), 'rematched byte-duplicate groups', len(rejected), flush=True)
            return panel, result
        rejected.update(duplicates)
    raise RuntimeError('Unable to allocate distinct cached originals after duplicate audit')


def main():
    config = json.loads(Path('config_r11.json').read_text())
    previous = prior_records()
    excluded = {name: {row[2] for row in previous[name]} for name in config['domains']}
    assert [len(excluded[name]) for name in config['domains']] == [4814, 2837]
    old_chest = sorted({row[0] for row in previous['chest']})
    with ThreadPoolExecutor(max_workers=8) as workers:
        chest_hashes = set(workers.map(fingerprint, (ROOT / name for name in old_chest)))
    coco_hashes = json.loads((Path('..') / PRIOR_DIRS[-1] / 'image_hashes.json').read_text())
    reserved_hashes = [json.loads((run / 'image_hashes.json').read_text())['coco'] for run in PROTECTED]
    assert len(coco_hashes) + sum(map(len, reserved_hashes)) == len(excluded['coco'])
    old = {'chest': chest_hashes,
           'coco': set(coco_hashes.values()) | {row[1] for ledger in reserved_hashes for row in ledger.values()}}
    pools = {'chest': chest(), 'coco': coco_pool(config['formal_classes']['coco'])}
    panels, receipts = {}, {}
    for name in config['domains']:
        domain_config = dict(config, support_pool_per_class=config['support_pool_per_class'][name])
        panels[name], receipts[name] = audit_panel(pools[name], excluded[name], old[name], domain_config, name)
    for path, result in [('test.json', panels), ('image_hashes.json', receipts)]:
        with Path(path).open('x') as destination:
            json.dump(result, destination, separators=(',', ':'))


if __name__ == '__main__':
    main()
