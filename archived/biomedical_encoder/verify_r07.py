import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


def compare(a, b, location='result'):
    assert type(a) is type(b), location
    if isinstance(a, dict):
        assert a.keys() == b.keys(), location
        return max((compare(a[key], b[key], f'{location}.{key}') for key in a), default=0.)
    if isinstance(a, list):
        assert len(a) == len(b), location
        return max((compare(x, y, f'{location}[{i}]') for i, (x, y) in enumerate(zip(a, b))), default=0.)
    if isinstance(a, float):
        assert math.isclose(a, b, rel_tol=0, abs_tol=1e-12), (location, a, b)
        return abs(a - b)
    assert a == b, location
    return 0.


def verify(study, output):
    for line in (study / 'frozen.sha').read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = study / relative
        assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative

    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
    script = [sys.executable, '-B', 'evaluate_extension.py']
    for tag, source in [('b32', 'reference/source_b32.npz'), ('biomed', 'biomed/source.npz')]:
        stored, regenerated = study / tag, output / tag
        assert (stored / 'gpu_exit.txt').read_text().strip() == '0'
        regenerated.mkdir()
        for cache in ('target_fit.npz', 'test.npz'):
            shutil.copyfile(stored / cache, regenerated / cache)
        subprocess.run([*script, source, str(regenerated)], cwd=study, env=env, check=True)
        a, b = (json.loads((path / 'results.json').read_text()) for path in (stored, regenerated))
        with np.load(stored / 'paired.npz') as original, np.load(regenerated / 'paired.npz') as rerun:
            assert original.files == rerun.files
            for key in original.files:
                np.testing.assert_array_equal(original[key], rerun[key])
        print(study.name, tag, 'maximum absolute difference', compare(a, b), flush=True)

    comparison = output / 'backbone_comparison.json'
    subprocess.run([*script, 'compare', str(output / 'b32'), str(output / 'biomed'), str(comparison)],
                   cwd=study, env=env, check=True)
    a = json.loads((study / comparison.name).read_text())
    b = json.loads(comparison.read_text())
    print(study.name, 'between-backbone maximum absolute difference', compare(a, b), flush=True)

    for native, biomedical in [('reference/source_b32.npz','biomed/source.npz'),
                               ('b32/test.npz','biomed/test.npz'),('b32/target_fit.npz','biomed/target_fit.npz')]:
        with np.load(study / native) as generic, np.load(study / biomedical) as specific:
            assert str(generic['weights_sha']) == str(specific['text_anchor_sha'])
            np.testing.assert_array_equal(generic['manifest_sha'],specific['manifest_sha'])
            for key in generic.files:
                if key.endswith('_text'):
                    np.testing.assert_array_equal(generic[key],specific[key])
    print('All B/32 text-anchor score arrays are bitwise identical across visual towers.', flush=True)


if __name__ == '__main__':
    verify(*(Path(arg).resolve() for arg in sys.argv[1:]))
