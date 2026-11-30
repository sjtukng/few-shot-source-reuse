import itertools
import json
import random
import sys
from pathlib import Path

from audit_manifest import fingerprint, query_records, support_records
from inventory import chest, groups, task_panel
from prepare import ROOT, match_groups


STAGES = ('target_fit', 'test')


def staged_panels(pool, cfg):
    repeat = {label: {origin: scans for origin, scans in records.items() if len(scans) >= cfg['views_per_group']}
              for label, records in pool.items()}
    support_count, query_count = cfg['pool_groups_per_class'], cfg['queries_per_class']
    for labels in itertools.combinations(sorted(repeat), cfg['ways']):
        try:
            support = match_groups(labels, repeat, 2*support_count, random.Random(cfg['metadata_seed']))
            support_ids = set(itertools.chain.from_iterable(support.values()))
            unused = {label: {origin: scans for origin, scans in pool[label].items() if origin not in support_ids}
                      for label in labels}
            query = match_groups(labels, unused, 2*query_count, random.Random(cfg['panel_seed']))
        except AssertionError:
            continue
        output = {}
        for i, stage in enumerate(STAGES):
            sample = {'support': {label: {origin: repeat[label][origin] for origin in support[label][i*support_count:(i+1)*support_count]}
                                  for label in labels},
                      'query': {label: {origin: unused[label][origin] for origin in query[label][i*query_count:(i+1)*query_count]}
                                for label in labels}}
            output[stage] = task_panel(list(labels), sample, query_count, cfg, stage, cfg['panel_seed']+i)
        return output
    raise RuntimeError('No five-class role allocation meets the locked support and query quotas')


def main(priors):
    cfg = json.loads(Path('config.json').read_text())
    old = [json.loads((prior/(stage+'.json')).read_text())['chest'] for prior in priors for stage in STAGES]
    records = [row for panel in old for row in support_records(panel)+query_records(panel)]
    seen = {row[2] for row in records}
    assert len(seen) == 3614, len(seen)
    prior_hashes = {fingerprint(ROOT/path) for path in sorted({row[0] for row in records})}
    pool = chest()
    removed = set()
    while True:
        fresh = {label: {origin: records for origin, records in rows.items() if origin not in seen|removed}
                 for label, rows in pool.items()}
        output = staged_panels(fresh, cfg)
        hashes, owner, duplicates = {}, {}, set()
        roles = set(seen)
        for stage, panel in output.items():
            support, query = groups(panel)
            assert len(query) == cfg['ways']*cfg['queries_per_class']
            assert roles.isdisjoint(support|query)
            roles.update(support|query)
            for name, _, patient in support_records(panel)+query_records(panel):
                if name in hashes:
                    assert patient == hashes[name][0]
                    continue
                digest = fingerprint(ROOT/name)
                if digest in prior_hashes:
                    duplicates.add(patient)
                if digest in owner:
                    duplicates.update((patient,owner[digest]))
                owner[digest] = patient
                hashes[name] = [patient,digest,stage]
        if not duplicates:
            break
        removed.update(duplicates)
        print('Exact duplicate patient groups excluded:',len(duplicates),'total',len(removed),flush=True)
    for stage, panel in output.items():
        support, query = groups(panel)
        print(stage,'classes',panel['classes'],'supports',len(support),'queries',len(query),flush=True)
        with Path(stage+'.json').open('x') as handle:
            json.dump({'chest':panel},handle,separators=(',',':'))
    with Path('image_hashes.json').open('x') as handle:
        json.dump(hashes,handle,separators=(',',':'))
    print('Prior patients:',len(seen),'selected new images:',len(hashes),'duplicate patients excluded:',len(removed),flush=True)


if __name__ == '__main__':
    main([Path(arg) for arg in sys.argv[1:]])
