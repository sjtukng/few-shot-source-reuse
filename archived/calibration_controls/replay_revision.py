"""Replay R09 through R11 from archived scores in an empty destination."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


SEALED = {'test.json', 'image_hashes.json'}
RUN = '''
import importlib, json, sys
from pathlib import Path
from unittest.mock import patch

name, test_sha, stage, model = sys.argv[1:]
module = importlib.import_module('study_' + name)
cfg = json.loads(module.CONFIG.read_text())
fingerprint = module.fingerprint
if test_sha:
    assert stage == 'dev'
    with patch.object(module, 'fingerprint',
                      lambda p: test_sha if Path(p) == Path('test.json') else fingerprint(p)):
        module.run(stage, model, cfg)
else:
    module.run(stage, model, cfg)
'''


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_checksums(source, name):
    full = (source / 'test.json').is_file()
    test_sha = ''
    for filename in (f'{name}_frozen.sha', 'inputs.sha', 'data.sha', 'proposal.sha'):
        for line in (source / filename).read_text().splitlines():
            expected, item = line.split(maxsplit=1)
            if item == 'test.json' and not full:
                assert not test_sha or test_sha == expected
                test_sha = expected
            if full or item not in SEALED:
                path = source / item
                if name == 'r09' and filename == 'proposal.sha' and item == 'study_r09.py':
                    path = source / 'preflight_compat' / item
                assert digest(path) == expected, (filename, item)
    return test_sha


def compare(old, new):
    assert type(old) == type(new), (type(old), type(new))
    if isinstance(old, dict):
        assert old.keys() == new.keys()
        return max((compare(old[key], new[key]) for key in old), default=0.)
    if isinstance(old, list):
        assert len(old) == len(new)
        return max((compare(x, y) for x, y in zip(old, new)), default=0.)
    if isinstance(old, float):
        assert math.isclose(old, new, abs_tol=1e-12, rel_tol=0), (old, new)
        return abs(old - new)
    assert old == new, (old, new)
    return 0.


def compare_npz(old, new):
    with np.load(old) as x, np.load(new) as y:
        assert set(x.files) == set(y.files)
        delta = 0.
        for key in x.files:
            if np.issubdtype(x[key].dtype, np.floating):
                np.testing.assert_allclose(x[key], y[key], atol=1e-12, rtol=0, err_msg=key)
                delta = max(delta, float(np.max(np.abs(x[key] - y[key]))))
            else:
                np.testing.assert_array_equal(x[key], y[key], err_msg=key)
    return delta


def replay(source, destination):
    destination.mkdir()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='3', PYTHONDONTWRITEBYTECODE='1')
    for name in ('r09', 'r10', 'r11'):
        origin, out = source / name, destination / name
        test_sha = verify_checksums(origin, name)
        recorded_dev = json.loads((origin / 'dev' / 'summary.json').read_text())
        if test_sha:
            assert recorded_dev['formal_manifest_sha256'] == test_sha
        out.mkdir()
        root_files = [*origin.glob('*.py'), origin / f'config_{name}.json', origin / 'test.json']
        for file in root_files:
            if file.is_file():
                shutil.copyfile(file, out / file.name)
        shutil.copytree(origin / 'inputs', out / 'inputs')
        stages = [('dev', 'b32', Path('dev'))]
        for tag in ('b32', 'l14'):
            if (origin / tag / 'test.npz').is_file():
                assert not test_sha and recorded_dev['qualified']
                (out / tag).mkdir()
                shutil.copyfile(origin / tag / 'test.npz', out / tag / 'test.npz')
                stages.append(('formal', tag, Path(tag) / 'formal'))
        for stage, model, subfolder in stages:
            subprocess.run([sys.executable, '-B', '-c', RUN, name, test_sha, stage, model],
                           cwd=out, env=env, check=True)
            a, b = origin / subfolder, out / subfolder
            outcome_delta = compare(json.loads((a / 'summary.json').read_text()), json.loads((b / 'summary.json').read_text()))
            score_delta = max(compare_npz(a / file.name, file) for file in b.glob('*_paired.npz'))
            print(name, stage, model, 'maximum absolute differences', outcome_delta, score_delta, flush=True)


if __name__ == '__main__':
    replay(*(Path(arg).resolve() for arg in sys.argv[1:]))
