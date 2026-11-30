"""Replay the matched support substitution from frozen cosine arrays."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
METHODS = ("packet", "nearest", "prototype")


def classify(cos, gram, shared, single):
    # cos: episode, example, support image. Columns index group, class, view.
    common = cos[:, :, shared]                 # episode, example, 2 groups, 5 classes, 2 views
    spare = cos[:, :, single]                  # episode, example, 5 classes
    logits = np.exp(20 * common).mean(-1)
    spare_logits = np.exp(20 * spare)
    packet = (logits / logits.sum(-1, keepdims=True)).sum(2)
    packet += spare_logits / spare_logits.sum(-1, keepdims=True)
    nearest = np.maximum(common.max(axis=(2, 4)), spare)
    ids = np.concatenate((shared.transpose(1, 0, 2).reshape(5, 4), single[:, None]), axis=1)
    # The squared norm of each sum of five unit features is the sum of its Gram matrix.
    norm = np.sqrt(gram[:, ids[:, :, None], ids[:, None, :]].sum(axis=(2, 3)))
    prototype = (common.sum(axis=(2, 4)) + spare) / norm[:, None, :]
    return np.stack([scores.argmax(-1) for scores in (packet, nearest, prototype)], axis=1)


def paired_effects(data, domain):
    gram = data[domain + "_support_cos"].astype(float).reshape(64, 40, 40)
    query = data[domain + "_query_cos"].astype(float).reshape(64, 240, 40)
    labels = data[domain + "_target"]
    np.testing.assert_array_equal(labels, np.repeat(np.arange(5), 48))
    np.testing.assert_allclose(gram.diagonal(axis1=1, axis2=2), 1, atol=2e-5)
    np.testing.assert_allclose(gram, gram.transpose(0, 2, 1), atol=2e-5)
    indices = np.arange(40).reshape(4, 5, 2)
    held_delta = np.zeros((64, len(METHODS)))
    query_delta = np.zeros((64, len(METHODS), 240))
    for held in range(4):
        peer = (held + 1) % 4
        shared = indices[[j for j in range(4) if j not in (held, peer)]]
        for view in range(2):
            validation_ids = indices[held, :, view]
            combined = np.concatenate([gram[:, validation_ids], query], axis=1)
            truth = np.r_[np.arange(5), labels]
            hits = []
            for slot in (held, peer):
                singleton = indices[slot, :, 1 - view]
                assert not np.intersect1d(validation_ids, np.r_[shared.ravel(), singleton]).size
                hits.append((classify(combined, gram, shared, singleton) == truth).astype(float))
            diff = (hits[0] - hits[1]) * (100 / 8)
            held_delta += diff[:, :, :5].mean(-1)
            query_delta += diff[:, :, 5:]
    return held_delta, query_delta


def summarize(held, query):
    # Same episode draws and class-stratified query draws for each head in a cell.
    rng = np.random.default_rng(911301)
    replicates = []
    for _ in range(50):
        images = (rng.integers(48, size=(100, 5, 48)) + np.arange(5)[None, :, None] * 48).reshape(100, 240)
        weights = np.zeros((100, 240))
        np.add.at(weights, (np.arange(100)[:, None], images), 1 / 240)
        tasks = rng.integers(64, size=(100, 64))
        external = (weights @ query.reshape(-1, 240).T).reshape(100, 64, 3)
        external = external[np.arange(100)[:, None], tasks].mean(1)
        validation = held[tasks].mean(1)
        replicates.append(np.stack([validation, external, validation - external], axis=-1))
    intervals = np.percentile(np.concatenate(replicates), [2.5, 97.5], axis=0)
    v, q = held.mean(0), query.mean((0, 2))
    points = np.stack([v, q, v - q], axis=-1)
    return {name: {metric: {"point": points[m, i], "ci": intervals[:, m, i].tolist()}
                   for i, metric in enumerate(("validation", "query", "excess"))}
            for m, name in enumerate(METHODS)}


if __name__ == "__main__":
    inputs = json.loads((ROOT / "inputs.json").read_text())
    out = {}
    paired_arrays = {}
    for cell, entry in inputs.items():
        path = ROOT / entry["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        with np.load(path, allow_pickle=False) as data:
            assert data["manifest_sha"].item() == entry["manifest_sha"]
            held, query = paired_effects(data, entry["domain"])
        results = summarize(held, query)
        key = path.stem + "_" + entry["domain"]
        paired_arrays[key + "_validation_pp"] = held
        paired_arrays[key + "_query_pp"] = query
        assert abs(results["packet"]["excess"]["point"] - entry["archived_packet_excess_pp"]) < 1e-9
        out[cell] = results
        print(cell, *(round(results[m]["excess"]["point"], 3) for m in METHODS), flush=True)
    (ROOT / "effects.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(ROOT / "paired_effects.npz", **paired_arrays)
