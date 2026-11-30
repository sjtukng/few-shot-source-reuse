"""Verify and summarize the locked adapter experiment without CUDA."""
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_statistics import paired_summary, transitions


ROOT = Path(__file__).resolve().parent / "adapter"


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def verify_receipt(name):
    for row in (ROOT / name).read_text().splitlines():
        digest, filename = row.split()
        assert sha(filename) == digest, filename


if __name__ == "__main__":
    assert (ROOT / "fit.exit").read_text().strip() == "0"
    assert (ROOT / "data.exit").read_text().strip() == "0"
    verify_receipt("protocol.sha")
    verify_receipt("fit.sha")
    with np.load(ROOT / "predictions.npz", allow_pickle=False) as scores:
        assert scores["manifest_sha"] == sha("coco_manifest.json")
        assert scores["images_sha"] == sha("image_hashes.json")
        labels = scores["query_labels"]
        val_labels = scores["val_labels"]
        np.testing.assert_array_equal(labels, np.repeat(np.arange(5), 48))
        np.testing.assert_array_equal(val_labels, np.arange(5))
        result = {"evaluation_manifest_sha256": str(scores["manifest_sha"]),
                  "clip_checkpoint_sha256": str(scores["checkpoint_sha"]),
                  "clip_logit_scale": float(scores["logit_scale"]), "bootstrap_seed": 701940}
        for method in ("adapter", "packet"):
            val, qry = scores[method+"_val"], scores[method+"_query"]
            assert val.shape == (64, 8, 2, 5) and qry.shape == (64, 8, 2, 240)
            assert val.min() >= 0 and val.max() < 5 and qry.min() >= 0 and qry.max() < 5
            v, q = (array == ys for array, ys in ((val, val_labels), (qry, labels)))
            stats = paired_summary((100 * (v[:, :, 0].astype(float) - v[:, :, 1])).mean((1, 2)),
                                   (100 * (q[:, :, 0].astype(float) - q[:, :, 1])).mean(1), labels, 701940)
            result[method] = {**stats, "validation_pct_retain_replace": (100*v.mean((0, 1, 3))).tolist(),
                              "query_pct_retain_replace": (100*q.mean((0, 1, 3))).tolist(),
                              "transitions_pct": transitions(qry[:, :, 0], qry[:, :, 1], labels),
                              "excess_gate": bool(stats["excess"]["ci"][0] > 5),
                              "query_gate": bool(max(abs(x) for x in stats["query"]["ci"]) < 1)}
        alpha = scores["alpha"]
        assert alpha.shape == (64, 8, 2) and np.all((alpha >= .1) & (alpha <= .9))
        d = alpha[:, :, 0] - alpha[:, :, 1]
        result["alpha"] = {"mean_retain_replace": alpha.mean((0, 1)).astype(float).tolist(),
                           "mean_shift": float(d.mean()), "mean_absolute_shift": float(np.abs(d).mean())}
    report = json.dumps(result, indent=2) + "\n"
    (ROOT / "results.json").write_text(report)
    print(report, end="")
