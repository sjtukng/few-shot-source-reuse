import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path.home() / 'datasets'
PLANT_ROOT = ROOT / 'CropDiseases/PlantVillage-Dataset'
DOTA_ROOT = ROOT / 'DOTA-v1.0'
PREVIOUS_LEAF_CLASSES = {
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Corn_(maize)___Common_rust_',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___healthy', 'Tomato___Early_blight', 'Tomato___Spider_mites Two-spotted_spider_mite',
}


def leaf_pools(split_seed):
    group_map = json.loads((PLANT_ROOT / 'leaf_grouping/leaf-map.json').read_text())
    train, query = {}, {}
    for class_dir in sorted((PLANT_ROOT / 'raw/color').iterdir()):
        if not class_dir.is_dir() or class_dir.name in PREVIOUS_LEAF_CLASSES:
            continue
        if class_dir.name.startswith('Tomato___Spider_mites') or class_dir.name.startswith('Corn_(maize)___Common_rust'):
            continue
        grouped = defaultdict(list)
        seen = set()
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'} or '___' not in path.stem:
                continue
            source = path.stem.split('___', 1)[1].lower().strip()
            groups = {name for name in group_map.get(source, []) if name.rsplit(':::', 1)[0] == class_dir.name}
            if len(groups) != 1 or source in seen:
                continue
            group = groups.pop()
            grouped[group].append([str(path.relative_to(ROOT)), None, group])
            seen.add(source)
        for group, records in sorted(grouped.items()):
            token = hashlib.sha256(('{}|{}'.format(split_seed, group)).encode()).hexdigest()
            pool = query if int(token[:8], 16) % 4 == 0 else train
            pool.setdefault(class_dir.name, {})[group] = records
    return train, query


def dota_pool(split):
    pool = {}
    path = DOTA_ROOT / split
    for annotation in sorted((path / 'labelTxt').glob('*.txt')):
        parent = annotation.stem
        image = path / 'images' / (parent + '.png')
        if not image.is_file():
            continue
        relative = str(image.relative_to(ROOT))
        for row in annotation.read_text().splitlines():
            fields = row.split()
            if len(fields) != 10 or fields[-1] != '0':
                continue
            coords = list(map(float, fields[:8]))
            width = max(coords[::2]) - min(coords[::2])
            height = max(coords[1::2]) - min(coords[1::2])
            if min(width, height) < 20:
                continue
            cx = (max(coords[::2]) + min(coords[::2])) / 2
            cy = (max(coords[1::2]) + min(coords[1::2])) / 2
            radius = max(width, height) * .56
            bounds = [round(cx-radius), round(cy-radius), round(cx+radius), round(cy+radius)]
            records = pool.setdefault(fields[8], {}).setdefault(parent, [])
            item = [relative, bounds, parent]
            if item not in records:
                records.append(item)
    return pool


def match_groups(names, pools, count, rng):
    candidates = {name: sorted(pools[name]) for name in names}
    for groups in candidates.values():
        rng.shuffle(groups)
    slots = [(name, index) for name in sorted(names, key=lambda name: (len(candidates[name]), name))
             for index in range(count)]
    owners = {}

    def assign(slot, visited):
        for group in candidates[slot[0]]:
            if group in visited:
                continue
            visited.add(group)
            if group not in owners or assign(owners[group], visited):
                owners[group] = slot
                return True
        return False

    for slot in slots:
        assert assign(slot, set()), ('infeasible globally disjoint panel', slot)
    assigned = {slot: group for group, slot in owners.items()}
    return {name: [assigned[name, index] for index in range(count)] for name in names}


def make_panel(domain, train, query, cfg):
    available = {name: {group: views for group, views in groups.items() if len(views) >= 2}
                 for name, groups in train.items()}
    eligible = sorted(name for name, groups in available.items()
                      if len(groups) >= cfg['min_train_groups'] and len(query.get(name, {})) >= cfg['queries_per_class'])
    assert not set().union(*(groups for groups in train.values())).intersection(set().union(*(groups for groups in query.values())))
    rng = random.Random(cfg['class_seed'])
    assert len(eligible) >= cfg['ways'], (domain, eligible)
    names = sorted(rng.sample(eligible, cfg['ways']))
    test = {}
    query_groups = match_groups(names, query, cfg['queries_per_class'], rng)
    for name, groups in query_groups.items():
        test[name] = [rng.choice(query[name][group]) for group in groups]
    episodes = []
    for seed in cfg['episode_seeds']:
        rng = random.Random(seed)
        support = {}
        support_groups = match_groups(names, available, cfg['shots'], rng)
        for name, groups in support_groups.items():
            pairs = [rng.sample(available[name][group], 2) for group in groups[:cfg['shots']//2]]
            extra = [rng.choice(available[name][group]) for group in groups[cfg['shots']//2:]]
            support[name] = ([item for pair in pairs for item in pair],
                             [item for pair, new in zip(pairs, extra) for item in (pair[0], new)])
        episodes.append([[support[name][arm] for name in names] for arm in range(2)])
    return dict(classes=names, eligible=eligible, query=[test[name] for name in names], episodes=episodes)


def captions(domain, name):
    if domain == 'dota':
        item = name.replace('-', ' ')
        return ['an aerial photo of a {}.'.format(item), 'a satellite image showing a {}.'.format(item)]
    species, attribute = name.split('___')
    species, attribute = (re.sub(r'\s+', ' ', value.replace('_', ' ')).strip().lower() for value in (species, attribute))
    item = 'a healthy {} leaf'.format(species) if attribute == 'healthy' else 'a {} leaf with {}'.format(species, attribute)
    return ['a photo of {}.'.format(item), 'a close-up of {}.'.format(item)]


def main():
    cfg = json.loads(Path('config.json').read_text())
    pools = {'plant': leaf_pools(cfg['split_seed']), 'dota': (dota_pool('train'), dota_pool('val'))}
    for domain, (train, query) in pools.items():
        print(domain, {name: (sum(len(views) >= 2 for views in groups.values()), len(query.get(name, {})))
                       for name, groups in train.items()}, flush=True)
    if len(sys.argv) > 1:
        panels = {domain: make_panel(domain, train, query, cfg) for domain, (train, query) in pools.items()}
        Path(sys.argv[1]).open('x').write(json.dumps(panels, separators=(',', ':')))


if __name__ == '__main__':
    main()
