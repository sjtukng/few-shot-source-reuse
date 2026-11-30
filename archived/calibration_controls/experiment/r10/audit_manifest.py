import hashlib
import json
import sys
from pathlib import Path

from prepare import ROOT


def query_records(panel):
    return [item for row in panel['query'] for item in row]


def support_records(panel):
    return [item for task in panel['episodes'] for rows in task for cluster in rows for item in cluster]


def fingerprint(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(2**20),b''):
            checksum.update(block)
    return checksum.hexdigest()


def main(fast=False):
    manifest = {stage:json.loads(Path(stage+'.json').read_text()) for stage in ('target_fit','test')}
    assert len(manifest['test']) >= 2 and set(manifest['test']) == set(manifest['target_fit'])
    for domain in manifest['test']:
        seen, owners, paths = set(),{},{}
        for stage in manifest:
            panel = manifest[stage][domain]
            for task in panel['episodes']:
                groups = [rows[0][2] for line in task for rows in line]
                assert len(groups) == len(set(groups)) and all(len(group) == 2 and group[0] != group[1]
                                                               and group[0][2] == group[1][2] for items in task for group in items)
            for key,records in [('support',support_records(panel)),('query',query_records(panel))]:
                group_ids = {item[2] for item in records}
                if key == 'query':
                    assert len(records) == len(group_ids) == len(panel['classes'])*panel['queries_per_class']
                assert seen.isdisjoint(group_ids)
                seen.update(group_ids)
                for relative,_,group in records:
                    relative = Path(relative)
                    role = (stage,key,group)
                    assert not relative.is_absolute() and '..' not in relative.parts
                    if relative in paths:
                        assert paths[relative] == role
                    else:
                        paths[relative] = role
                        if not fast:
                            digest = fingerprint(ROOT/relative)
                            assert digest not in owners or owners[digest] == role, (domain,str(relative),owners.get(digest),role)
                            owners[digest] = role
                print(domain,stage,key,'independent origins',len(group_ids),flush=True)
        print(domain,'distinct files',len(paths),'exact-byte duplicates across origin or partition:', 'not checked' if fast else 'none',flush=True)


if __name__ == '__main__':
    main('metadata-only' in sys.argv)
