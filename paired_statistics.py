"""Paired percentile intervals with episode and within-class query resampling."""
import numpy as np


def paired_summary(val, query, labels, seed, mask=None):
    """Summarize episode-level validation and episode-by-query signed changes in pp."""
    if mask is None:
        mask = np.ones(len(labels), dtype=bool)
    by_class = [np.flatnonzero((labels == c) & mask) for c in np.unique(labels)]
    assert all(len(indices) > 1 for indices in by_class)
    groups = len(by_class)
    qmean = np.mean([query[:, indices].mean() for indices in by_class])
    point = np.array([val.mean(), qmean, val.mean() - qmean])
    rng = np.random.default_rng(seed)
    n = len(val)
    draws = []
    for _ in range(50):
        weights = np.zeros((100, len(labels)))
        for indices in by_class:
            draw = rng.choice(indices, size=(100, len(indices)), replace=True)
            np.add.at(weights, (np.arange(100)[:, None], draw), 1 / (groups * len(indices)))
        episodes = rng.integers(n, size=(100, n))
        v = val[episodes].mean(1)
        q = (weights @ query.T)[np.arange(100)[:, None], episodes].mean(1)
        draws.append(np.stack((v, q, v-q), axis=1))
    ci = np.percentile(np.concatenate(draws), (2.5, 97.5), axis=0).T
    return {name: {"point": float(value), "ci": bounds.tolist()}
            for name, value, bounds in zip(("validation", "query", "excess"), point, ci)}


def transitions(retain, replace, labels):
    """Expected rates per paired prediction, conditional on draws and queries."""
    valid_ret, valid_rep = retain == labels, replace == labels
    changes = (valid_ret & ~valid_rep, ~valid_ret & valid_rep, retain != replace)
    rates = {name: float(100 * array.mean())
             for name, array in zip(("wrong_to_right", "right_to_wrong", "label_changed"), changes)}
    assert abs(rates["wrong_to_right"] - rates["right_to_wrong"]
               - (valid_ret.astype(float) - valid_rep).mean() * 100) < 1e-10
    return rates
