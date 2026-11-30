"""Recover fold-level predictions from the frozen similarities."""
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_statistics import paired_summary, transitions
from replay import METHODS, classify


ROOT = Path(__file__).resolve().parent


def predictions(data, domain):
    gram = data[domain + "_support_cos"].astype(float).reshape(64, 40, 40)
    query = data[domain + "_query_cos"].astype(float).reshape(64, 240, 40)
    indices = np.arange(40).reshape(4, 5, 2)
    folds = []
    for held in range(4):
        peer = (held + 1) % 4
        shared = indices[[i for i in range(4) if i not in (held, peer)]]
        for view in range(2):
            validation = indices[held, :, view]
            combined = np.concatenate([gram[:, validation], query], axis=1)
            folds.append(np.stack([classify(combined, gram, shared, indices[slot, :, 1-view])
                                   for slot in (held, peer)], axis=0))
    return np.stack(folds).transpose(2, 0, 1, 3, 4)


def main():
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf8"))
    cohorts = json.loads((ROOT / "source_eligibility.json").read_text(encoding="utf8"))
    results, arrays = {}, {}
    for cell, entry in inputs.items():
        path = ROOT / entry["file"]
        domain = entry["domain"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        with np.load(path, allow_pickle=False) as data:
            assert data["manifest_sha"].item() == entry["manifest_sha"]
            preds = predictions(data, domain)
            labels = data[domain + "_target"]
        np.testing.assert_array_equal(labels, np.repeat(np.arange(5), 48))
        arrays[path.stem + "_" + domain] = preds
        result = {}
        for j, name in enumerate(METHODS):
            retain, replace = preds[:, :, 0, j], preds[:, :, 1, j]
            good = (retain == np.r_[np.arange(5), labels]).astype(float)
            diff = good - (replace == np.r_[np.arange(5), labels])
            val = 100 * diff[:, :, :5].mean((1, 2))
            qry = 100 * diff[:, :, 5:].mean(1)
            stats = transitions(retain[:, :, 5:], replace[:, :, 5:], labels)
            stats["net_pp"] = float(qry.mean())
            stats["excess_pp"] = float(val.mean() - qry.mean())
            if name == "packet":
                assert abs(stats["excess_pp"] - entry["archived_packet_excess_pp"]) < 1e-9
                if entry["manifest_sha"] == cohorts["manifest_sha"]:
                    selected = np.array(cohorts["domains"][domain]["query_mask"])
                    stats["eligibility_matched"] = paired_summary(val, qry, labels, 701941, selected)
            result[name] = stats
        results[cell] = result
        print(cell, result["packet"]["wrong_to_right"], result["packet"]["right_to_wrong"], flush=True)
    (ROOT / "prediction_diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(ROOT / "diagnostic_predictions.npz", **arrays)


if __name__ == "__main__":
    main()
