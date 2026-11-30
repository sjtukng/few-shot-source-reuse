"""Verify the final R09 authorization while formal scores remain sealed."""

import json
import sys
from pathlib import Path


def main(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    from audit_manifest import fingerprint

    method = Path(__file__).resolve().parent
    receipt = json.loads((method / 'formal_authorization_final.json').read_text())
    result = json.loads((method / 'target_fit.local_gate.json').read_text())
    assert receipt['stage'] == 'test' and receipt['created_before_formal_encoding']
    assert result['gate']['passed'] and receipt['method'] == result['method']
    assert receipt['protocol_sha256'] == fingerprint(method / 'AMENDMENT_1.md')
    assert receipt['config_sha256'] == fingerprint(method / 'config_final.json')
    assert receipt['method_sha256'] == fingerprint(method / 'evaluate_local.py')
    assert receipt['development_result_sha256'] == fingerprint(method / 'target_fit.local_gate.json')
    assert receipt['test_manifest_sha256'] == fingerprint(root / 'test.json')
    assert not (root / 'b32' / 'test.npz').exists()
    print('Final authorization verified. Formal query scores are absent.', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
