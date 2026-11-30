import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


SEALED_FILES = {'test.json', 'image_hashes.json'}
REPLAY_WITH_SEAL = '''
import sys
from pathlib import Path
from unittest.mock import patch
import qualification

fingerprint = qualification.fingerprint
test_sha, candidate = sys.argv[1:]
with patch.object(qualification, 'fingerprint',
                  lambda path: test_sha if Path(path) == Path('test.json') else fingerprint(path)):
    qualification.assess('target_fit', candidate)
'''


def compare(expected, actual):
    assert type(expected) is type(actual)
    if isinstance(expected,dict):
        assert expected.keys() == actual.keys()
        return max((compare(expected[key],actual[key]) for key in expected),default=0.)
    if isinstance(expected,list):
        assert len(expected) == len(actual)
        return max((compare(a,b) for a,b in zip(expected,actual)),default=0.)
    if isinstance(expected,float):
        assert math.isclose(expected,actual,rel_tol=0,abs_tol=1e-12),(expected,actual)
        return abs(expected-actual)
    assert expected == actual,(expected,actual)
    return 0.


def replay(source, destination):
    config = json.loads((source/'config.json').read_text())
    selected_file = source/'selected.txt'
    chosen = selected_file.read_text().strip() if selected_file.exists() else None
    has_test_manifest = (source/'test.json').is_file()
    stages = ('target_fit','test') if has_test_manifest else ('target_fit',)
    if not has_test_manifest:
        assert chosen is None and all(not (source/name).exists() for name in SEALED_FILES)
    if chosen is None:
        assert not any(source.glob('*/test.npz')) and not any(source.glob('*/formal_strength.json'))
    test_sha = None
    for manifest in ('prereg.sha','data.sha','frozen.sha','driver.sha','legacy_retry.sha'):
        for line in (source/manifest).read_text().splitlines():
            digest,name = line.split(maxsplit=1)
            if name == 'test.json':
                assert test_sha is None or digest == test_sha
                test_sha = digest
            if has_test_manifest or name not in SEALED_FILES:
                assert hashlib.sha256((source/name).read_bytes()).hexdigest() == digest,name
    assert test_sha
    destination.mkdir()
    for file in list(source.glob('*.py'))+[source/name for name in ('config.json',*(stage+'.json' for stage in stages))]:
        shutil.copyfile(file,destination/file.name)
    tags = ['b32',*[tag for tag in config['candidate_order'] if (source/tag/'qualification.json').is_file()]]
    seen_roles = set()
    for manifest in stages:
        panel = json.loads((source/(manifest+'.json')).read_text())['chest']
        support = {row[2] for episode in panel['episodes'] for category in episode for group in category for row in group}
        query = {row[2] for category in panel['query'] for row in category}
        assert len(support)==60 and len(query)==240 and support.isdisjoint(query)
        assert seen_roles.isdisjoint(support|query)
        seen_roles.update(support|query)
    for tag in tags:
        (destination/tag).mkdir()
        for filename in ('target_fit.npz','test.npz','source.npz'):
            path = source/tag/filename
            if path.is_file():
                assert filename=='target_fit.npz' or chosen in tags
                shutil.copyfile(path,destination/tag/filename)
    env = dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    script = [sys.executable,'-B','qualification.py']
    for candidate in tags[1:]:
        for stage,name in (('target_fit','qualification'),('test','formal_strength')):
            recorded = source/candidate/(name+'.json')
            if not recorded.is_file():
                continue
            old = json.loads(recorded.read_text())
            if chosen is None:
                assert stage == 'target_fit' and not old['stronger_gate_passed']
            assert old['test_manifest_sha'] == test_sha
            command = [*script,stage,candidate] if has_test_manifest else [
                sys.executable,'-B','-c',REPLAY_WITH_SEAL,test_sha,candidate]
            subprocess.run(command,cwd=destination,env=env,check=True,capture_output=True)
            new = json.loads((destination/candidate/recorded.name).read_text())
            print(candidate,stage,'replay maximum absolute difference',compare(old,new),flush=True)
    if chosen and (source/chosen/'formal_extra_controls.json').is_file():
        shutil.copytree(source/'reference',destination/'reference')
        for tag in ('b32',chosen):
            original_source = 'reference/source_b32.npz' if tag=='b32' else tag+'/source.npz'
            subprocess.run([sys.executable,'-B','evaluate_extension.py',original_source,tag],cwd=destination,
                           env=env,check=True,capture_output=True)
            subprocess.run([sys.executable,'-B','formal_controls.py',tag,chosen],cwd=destination,
                           env=env,check=True,capture_output=True)
            for file in ('results.json','formal_extra_controls.json'):
                old = json.loads((source/tag/file).read_text())
                new = json.loads((destination/tag/file).read_text())
                print(tag,file,'formal replay maximum absolute difference',compare(old,new),flush=True)
    print(f'Verified available frozen files and {len(seen_roles)} distinct patient roles.',flush=True)
    if not has_test_manifest:
        print('Formal manifest withheld; its dated SHA-256 matches every qualification receipt.',flush=True)


if __name__ == '__main__':
    replay(*(Path(arg).resolve() for arg in sys.argv[1:]))
