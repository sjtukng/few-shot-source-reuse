import hashlib
import json
from pathlib import Path

import numpy as np

from method_v5.evaluate_local import paired_statistics


root = Path(__file__).resolve().parent
method = root / "method_v5"
for receipt in ("formal_result.sha", "method_final.sha"):
    for line in (method / receipt).read_text().splitlines():
        expected, filename = line.split()
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == expected, filename

expected = json.loads((method / "test.local_final.json").read_text())
config = json.loads((root / "config.json").read_text())
amendment = json.loads((method / "config_final.json").read_text())
for key in ("bootstrap_seed", "bootstrap_draws"):
    config[key] = amendment[key]
with np.load(method / "test.local_final.npz", allow_pickle=False) as data:
    statistics, v4_mae, target_only_mae = paired_statistics(
        data["local_brier_by_query"], data["v4_brier_by_query"], data["local_curve"],
        data["v4_curve"], data["query_relative_risk"], config,
    )
    for label, array in (("local_only", "local_brier_by_query"), ("v4_fixed_transfer", "v4_brier_by_query")):
        np.testing.assert_allclose(data[array].mean(), expected["brier"][label], rtol=0, atol=1e-12)

for key, actual in statistics.items():
    reference = expected["statistics"][key]
    np.testing.assert_allclose([actual["point"], *actual["ci"]], [reference["point"], *reference["ci"]], rtol=0, atol=1e-12)
np.testing.assert_allclose(
    [v4_mae, target_only_mae],
    [expected["risk_curve_mae"]["v4_fixed_transfer"], expected["risk_curve_mae"]["local_only"]],
    rtol=0, atol=1e-12,
)
brier = statistics["brier_v4_minus_local"]
curve = statistics["curve_mae_v4_minus_local"]
relative = statistics["curve_mae_relative_gain"]
assert (brier["point"] >= amendment["min_brier_gain"] and brier["ci"][0] > 0) == expected["gate"]["brier"]
assert (relative["point"] >= amendment["min_curve_relative_gain"] and curve["ci"][0] > 0) == expected["gate"]["curve"]
print(json.dumps({"execution": "PASS", "statistics": statistics, "gate": expected["gate"]}, indent=2))
