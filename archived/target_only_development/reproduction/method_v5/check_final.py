"""Validate the amended R09 plan and preserve the formal panel lock."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root):
    method = Path(__file__).resolve().parent
    config = json.loads((method / 'config_final.json').read_text())
    amendment = (method / 'AMENDMENT_1.md').read_text(encoding='utf-8')
    assert '开发结果后、读取正式查询结果前登记' in amendment
    assert 'target-only grouped-CV' in amendment
    assert '0.00056' in amendment and '0.984' in amendment
    assert config['method'] == 'target_only_grouped_cv'
    assert config['bootstrap_draws'] == 5000 and config['bootstrap_seed'] == 917233
    assert config['min_brier_gain'] == 0.005 and config['min_curve_relative_gain'] == 0.10
    assert config['gpu_seconds'] == 1200 and config['max_run_reservations'] == 7

    for receipt in ('prereg.sha', 'data.sha', 'frozen.sha', 'driver.sha', 'legacy_retry.sha'):
        for line in (root / receipt).read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            assert sha(root / name) == expected, (receipt, name)
    for line in (method / 'method.sha').read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        assert sha(root / name) == expected, name
    with np.load(root / 'b32' / 'target_fit.npz') as development:
        assert development['stage'].item() == 'target_fit'
        assert development['model'].item() == config['model']
        assert len(development['chest_episode_seeds']) == config['tasks']
        assert len(development['chest_target']) == config['query_patients']
        assert development['chest_classes'].tolist() == config['query_classes']
    pilot = json.loads((method / 'target_fit.json').read_text())
    assert pilot['stage'] == 'target_fit' and pilot['gate']['passed']
    assert pilot['model'] == config['model'] and pilot['top1_identical']
    local_dev = json.loads((method / 'target_fit.local_gate.json').read_text())
    assert local_dev['stage'] == 'target_fit' and local_dev['method'] == config['method']
    assert local_dev['gate']['passed']
    assert not (root / 'b32' / 'test.npz').exists()

    jobs = [line for line in (root / 'submission.log').read_text().splitlines() if 'R08-' in line]
    assert len(jobs) == 5
    for line in (method / 'method_final.sha').read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        assert sha(root / name) == expected

    print(json.dumps({
        'final_plan_check': 'PASS',
        'formal_manifest_sha256': sha(root / 'test.json'),
        'development_manifest_sha256': sha(root / 'target_fit.json'),
        'development_gate': 'PASS',
        'formal_score_present': (root / 'b32' / 'test.npz').exists(),
        'existing_run_reservations': len(jobs),
        'reserved_formal_gpu_jobs': 1,
        'remaining_reserved_capacity': config['max_run_reservations'] - len(jobs) - 1,
        'method_sha256': sha(method / 'evaluate_local.py'),
    }, indent=2), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
