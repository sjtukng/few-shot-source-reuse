import json
import sys
from collections import defaultdict
from pathlib import Path

from audit_manifest import fingerprint, query_records, support_records
from inventory import chest, groups, panels, select
from prepare import ROOT


def main(priors):
    cfg = json.loads(Path('config.json').read_text())
    stages = ('target_fit', 'test')
    old = [json.loads((prior / (stage + '.json')).read_text())['chest'] for prior in priors for stage in stages]
    old_records = [row for panel in old for row in support_records(panel) + query_records(panel)]
    excluded = {row[2] for row in old_records}
    pool = defaultdict(dict, {label: {key: values for key, values in rows.items() if key not in excluded}
                              for label, rows in chest().items()})
    parts, counts = panels('chest', pool, cfg)
    found = select('chest', parts, counts, cfg)
    assert found is not None
    seen, used_paths = set(excluded), {}
    fingerprints = {fingerprint(ROOT / path) for path in sorted({row[0] for row in old_records})}
    for stage in stages:
        panel = found[stage]
        support, query = groups(panel)
        assert seen.isdisjoint(support | query)
        seen.update(support | query)
        print(stage, panel['classes'], 'support patients', len(support), 'query patients', len(query), flush=True)
        for episode in panel['episodes']:
            origins = [pair[0][2] for line in episode for pair in line]
            assert len(origins) == len(set(origins))
        for path, _, patient in support_records(panel) + query_records(panel):
            if path in used_paths:
                assert used_paths[path][0] == patient
                continue
            checksum = fingerprint(ROOT / path)
            assert checksum not in fingerprints, path
            fingerprints.add(checksum)
            used_paths[path] = [patient, checksum]
    for stage, panel in found.items():
        with Path(stage + '.json').open('x', encoding='utf-8') as handle:
            json.dump({'chest': panel}, handle, separators=(',', ':'))
    with Path('image_hashes.json').open('x', encoding='utf-8') as handle:
        json.dump(used_paths, handle, separators=(',', ':'))
    print('Excluded prior patients', len(excluded), 'new radiographs with unique bytes', len(used_paths), flush=True)


if __name__ == '__main__':
    main([Path(arg) for arg in sys.argv[1:]])
