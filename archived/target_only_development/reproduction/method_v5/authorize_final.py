"""Authorize the pre-registered local-only method after its development gate."""

import json
import sys
from pathlib import Path


def main(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    from audit_manifest import fingerprint

    method = Path(__file__).resolve().parent
    config = json.loads((method / 'config_final.json').read_text())
    result_path = method / 'target_fit.local_gate.json'
    result = json.loads(result_path.read_text())
    assert result['gate']['passed'] and result['method'] == config['method']
    assert result['manifest_sha256'] == fingerprint(root / 'target_fit.json')
    assert result['top1_identical']
    assert not (root / 'b32' / 'test.npz').exists()
    receipt = {
        'stage': 'test',
        'created_before_formal_encoding': True,
        'method': config['method'],
        'model': config['model'],
        'protocol_sha256': fingerprint(method / 'AMENDMENT_1.md'),
        'config_sha256': fingerprint(method / 'config_final.json'),
        'method_sha256': fingerprint(method / 'evaluate_local.py'),
        'development_result_sha256': fingerprint(result_path),
        'test_manifest_sha256': fingerprint(root / 'test.json'),
    }
    with (method / 'formal_authorization_final.json').open('x', encoding='utf-8') as handle:
        json.dump(receipt, handle, indent=2)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
