import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from prepare import ROOT, match_groups


DOMAINS = ('chest', 'derm', 'coco')


def partition_id(domain, group, seed):
    return int.from_bytes(hashlib.sha256('{}|{}|{}'.format(domain, group, seed).encode()).digest()[:8], 'big') % 100


def add(pool, name, group, path, box=None):
    record = [str(path.relative_to(ROOT)), box, group]
    if record not in pool[name][group]:
        pool[name][group].append(record)


def chest():
    images = ROOT/'ChestX/images'
    by_image = defaultdict(list)
    for path in sorted(images.glob('*/*.png')):
        match = re.fullmatch(r'patient_(\d+)_scan_(\d+)', path.stem)
        if match:
            by_image[tuple(map(int, match.groups()))].append(path)
    pool = defaultdict(lambda: defaultdict(list))
    for (patient, _), paths in by_image.items():
        if len(paths) == 1:
            add(pool, paths[0].parent.name, 'patient:'+str(patient), paths[0])
    print('chest ambiguous or duplicate scan IDs excluded:', sum(len(paths) > 1 for paths in by_image.values()), flush=True)
    return pool


def derm(metadata):
    images = ROOT/'ISIC2018/images'
    with metadata.open(encoding='utf-8-sig', newline='') as source:
        text = source.readline()
        source.seek(0)
        labels = {record['image_id']: (record['lesion_id'], record['dx'].upper()) for record in
                  csv.DictReader(source, delimiter='\t' if '\t' in text else ',') if record['lesion_id']}
    pool = defaultdict(lambda: defaultdict(list))
    used = set()
    for path in sorted(images.glob('*/*')):
        if path.is_file() and path.stem in labels and path.stem not in used:
            group, label = labels[path.stem]
            if label == path.parent.name:
                add(pool, label, 'lesion:'+group, path)
                used.add(path.stem)
    print('derm image/label metadata matches:', len(used), 'of', len(labels), flush=True)
    return pool


def coco(excluded):
    directory = ROOT/'COCO2017_K'
    annotations = json.loads((directory/'annotations/instances_val2017.json').read_text())
    names = {entry['id']: entry['name'] for entry in annotations['categories']}
    unused_images = {entry['id']: entry for entry in annotations['images'] if entry['id'] not in excluded}
    by_label = defaultdict(lambda: defaultdict(list))
    for mark in annotations['annotations']:
        image = unused_images.get(mark['image_id'])
        if image is None or mark['iscrowd']:
            continue
        left, top, width, height = mark['bbox']
        if min(width, height) < 24:
            continue
        side = min(max(width, height)*1.12, image['width'], image['height'])
        cx = min(max(left+width/2, side/2), image['width']-side/2)
        cy = min(max(top+height/2, side/2), image['height']-side/2)
        crop = [math.floor(cx-side/2), math.floor(cy-side/2), math.ceil(cx+side/2), math.ceil(cy+side/2)]
        path = directory/'val2017'/image['file_name']
        if path.is_file():
            add(by_label, names[mark['category_id']], 'image:'+str(mark['image_id']), path, crop)
    print('coco images remaining after excluding prior study:', len(unused_images), flush=True)
    return by_label


def panels(domain, pool, cfg):
    parts = {stage: {'support': defaultdict(dict), 'query': defaultdict(dict)} for stage in ('target_fit','test')}
    for label, groups in pool.items():
        for group, values in groups.items():
            bucket = partition_id(domain, group, cfg['metadata_seed'])
            part = 'target_fit' if bucket < 42 else 'test'
            side = 'support' if bucket < 20 or 42 <= bucket < 65 else 'query'
            if side == 'support' and len(values) < cfg['views_per_group']:
                continue
            parts[part][side][label][group] = values
    counts = {name: [[len(part[side][name]) for side in ('support','query')] for part in parts.values()] for name in sorted(pool)}
    print(domain, 'patient/lesion/scene group counts (target-fit support/query; test support/query):', counts, flush=True)
    return parts, counts


def task_panel(names, pool, query_count, config, stage, seed):
    rng = random.Random(seed)
    query_allocation = match_groups(names, pool['query'], query_count, rng)
    query = [[rng.choice(pool['query'][name][group]) for group in query_allocation[name]] for name in names]
    seeds = sorted(rng.sample(range(1,100000000),config['tasks']))
    episodes = []
    for task_seed in seeds:
        draw = random.Random(task_seed)
        matched = match_groups(names, pool['support'], config['groups_per_class'], draw)
        episodes.append([[draw.sample(pool['support'][label][group], config['views_per_group']) for group in matched[label]] for label in names])
    return dict(classes=names, query=query, episodes=episodes, episode_seeds=seeds,
                queries_per_class=query_count, stage=stage)


def select(domain, parts, counts, config):
    seed = config['panel_seed'] + DOMAINS.index(domain)*10000
    for query_count in config['query_ladder']:
        eligible = [name for name, numbers in counts.items()
                    if all(support >= config['min_repeat_groups'] and query >= query_count for support, query in numbers)]
        order = list(itertools.combinations(eligible, config['ways']))
        random.Random(seed).shuffle(order)
        for possible in order:
            try:
                return {stage: task_panel(list(possible), part, query_count, config, stage, seed+index)
                        for index,(stage,part) in enumerate(parts.items())}
            except AssertionError:
                pass
    return None


def groups(panel):
    support = {record[2] for episode in panel['episodes'] for rows in episode for group in rows for record in group}
    query = [record[2] for rows in panel['query'] for record in rows]
    assert len(set(query)) == len(query) and support.isdisjoint(query)
    return support, set(query)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('config',type=Path)
    cli.add_argument('excluded_coco',type=Path)
    cli.add_argument('--derm-metadata',type=Path)
    cli.add_argument('--write',action='store_true')
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text())
    exclude = {int(line) for line in args.excluded_coco.read_text().splitlines()}
    source = {'chest':chest(), 'coco':coco(exclude)}
    if args.derm_metadata is not None:
        source['derm'] = derm(args.derm_metadata)
    final = {'target_fit':{},'test':{}}
    for domain, pool in source.items():
        parts, counts = panels(domain,pool,cfg)
        found = select(domain,parts,counts,cfg)
        if found is None:
            print(domain, 'ineligible at minimum preread quota', flush=True)
            continue
        prior = set()
        for stage,panel in found.items():
            support, query = groups(panel)
            assert prior.isdisjoint(support|query)
            prior.update(support|query)
            final[stage][domain] = panel
            print('eligible',domain,stage,panel['classes'],len(support),len(query),flush=True)
    if args.write:
        for stage, results in final.items():
            with Path(stage+'.json').open('x') as destination:
                json.dump(results,destination,separators=(',',':'))


if __name__ == '__main__':
    main()
