"""Descriptive analysis on the previously evaluated target-only ChestX panel."""
import json
from pathlib import Path

import numpy as np


root = Path(__file__).resolve().parent
with np.load(root / "scores" / "chest_formal.npz") as scores:
    cosine = scores["chest_query_cos"].astype(float)
    y = scores["chest_target"]
    assert scores["manifest_sha"].item() == "115ed1552857cb2dc6b29c8ec46e7ab12b1476c3ff2f518c6e4733c611c4c847"
    np.testing.assert_array_equal(y, np.repeat(np.arange(5), 48))
affinity = np.exp(20 * cosine).mean(axis=-1)
prob = (affinity / affinity.sum(axis=-1, keepdims=True)).mean(axis=2)
identity = ((prob - np.eye(5)[y]) ** 2).sum(axis=-1)
with np.load(root / "scores" / "formal_losses.npz") as saved:
    local = saved["local_brier_by_query"]
    v4 = saved["v4_brier_by_query"]
delta = np.stack([identity - local, v4 - local], axis=1)
rng = np.random.default_rng(917233)
replicates = []
for _ in range(50):
    images = (rng.integers(48, size=(100, 5, 48)) + np.arange(5)[None, :, None] * 48).reshape(100, 240)
    tasks = rng.integers(64, size=(100, 64))
    weights = np.zeros((100, 240))
    np.add.at(weights, (np.arange(100)[:, None], images), 1 / 240)
    values = (weights @ delta.reshape(-1, 240).T).reshape(100, 64, 2)
    replicates.append(values[np.arange(100)[:, None], tasks].mean(axis=1))
ci = np.percentile(np.concatenate(replicates), [2.5, 97.5], axis=0)
np.testing.assert_allclose(ci[:, 1], [0.0026192674802047846, 0.01260826734657969], atol=1e-12)
report = dict(identity=float(identity.mean()), target_only=float(local.mean()), transfer=float(v4.mean()),
              uniform=0.8, identity_minus_target=float(delta[:, 0].mean()),
              paired_ci=ci[:, 0].tolist(), bootstrap_seed=917233, draws=5000)
print(json.dumps(report, indent=2))
(root / "identity.json").write_text(json.dumps(report, indent=2) + "\n")
