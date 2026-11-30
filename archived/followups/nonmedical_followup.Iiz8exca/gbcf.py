import json
import sys
from pathlib import Path

import numpy as np


DOMAINS = ('plant', 'dota')


def normalized_exp(logits):
    exponent = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exponent / exponent.sum(axis=-1, keepdims=True)


def packet_probability(cosine, temperature):
    return normalized_exp(np.log(np.exp(cosine * temperature).mean(axis=-1)))


def data_panel(data, domain, cfg):
    support, query, words, query_words, labels = (data[domain + '_' + key].astype(float) for key in
                                                  ('support_cos', 'query_cos', 'support_text', 'query_text', 'target'))
    groups, ways, views = cfg['groups_per_class'], cfg['ways'], cfg['views_per_group']
    support_text = normalized_exp(words * cfg['text_temperature'])
    query_text = normalized_exp(query_words * cfg['text_temperature'])
    full_packets = packet_probability(support, cfg['visual_temperature'])
    rows = np.arange(groups * ways * views).reshape(groups, ways, views)
    blocked, native, variance = (np.empty_like(support_text) for _ in range(3))
    for held, image_rows in enumerate(rows):
        flattened = image_rows.ravel()
        remaining = np.arange(groups) != held
        other = full_packets[:, flattened][:, :, remaining]
        blocked[:, flattened] = other.mean(axis=2)
        variance[:, flattened] = other.var(axis=2, ddof=1)
        for view in range(views):
            val_rows = image_rows[:, view]
            kept = np.arange(views) != view
            native_packet = packet_probability(support[:, val_rows, held][..., kept], cfg['visual_temperature'])
            native[:, val_rows] = (full_packets[:, val_rows][:, :, remaining].sum(2) + native_packet) / groups
    query_packets = packet_probability(query, cfg['visual_temperature'])
    labels = labels.astype(int)
    return dict(val_text=support_text, val_vis=blocked, val_native=native,
                val_y=np.tile(np.repeat(np.arange(ways), views), groups), var=variance.sum(-1),
                query_text=np.broadcast_to(query_text, (len(support),) + query_text.shape),
                query_vis=query_packets.mean(axis=2), query_y=labels,
                query_packet_variance=query_packets.var(axis=2, ddof=1).sum(-1))


def brier_coeff(text, visual, truth):
    err = text - np.eye(text.shape[-1])[truth]
    delta = visual - text
    return np.stack([2 * (err * delta).sum(-1), (delta ** 2).sum(-1)], -1), (err ** 2).sum(-1)


def full_scores(panel, grid):
    text, visual, truth = (panel[key] for key in ('query_text', 'query_vis', 'query_y'))
    coeff, intercept = brier_coeff(text, visual, truth)
    curve = np.einsum('eqk,wk->ewq', coeff, np.stack([grid, grid ** 2], 1))
    choice = ((1 - grid[None, :, None, None]) * text[:, None] + grid[None, :, None, None] * visual[:, None]).argmax(-1)
    return curve, curve + intercept[:, None], choice == truth


def v1_estimators(panel, cfg, grid):
    coefs, _ = brier_coeff(panel['val_text'], panel['val_vis'], panel['val_y'])
    native_coefs, _ = brier_coeff(panel['val_text'], panel['val_native'], panel['val_y'])
    group_count = cfg['groups_per_class']
    group_gap = 1 / (group_count - 1) - 1 / group_count
    budget_term = group_gap * panel['var'].mean(1, keepdims=True) * grid[None] ** 2
    powers = np.stack([grid, grid ** 2], 1)
    raw = coefs.mean(1) @ powers.T
    return dict(blocked=raw, v1=raw-budget_term, pseudo=raw-budget_term/cfg['views_per_group'],
                native=native_coefs.mean(1) @ powers.T)


def evaluate_panel(panel, cfg, fixed, estimates, chosen_name, rng):
    grid = np.asarray(cfg['grid'])
    relative, risk, correct = full_scores(panel, grid)
    ways, per_class = cfg['ways'], cfg['queries_per_class']
    tasks, _, query_count = relative.shape
    order = np.arange(tasks)
    selected = {name: scores.argmin(axis=1) for name, scores in estimates.items()}
    selected['fixed'] = np.full(tasks, fixed, dtype=int)
    chosen = selected[chosen_name]
    blocked = selected['blocked']
    loss_cell = risk[order, chosen]
    scores = np.stack([risk[order, blocked] - loss_cell, risk[:, fixed] - loss_cell,
                       100 * (correct[order, chosen].astype(float) - correct[:, fixed])], axis=1)
    true_curve = relative.mean(-1)
    mae = {name: np.abs(curve[:, 1:] - true_curve[:, 1:]).mean() for name, curve in estimates.items()}
    contrast = np.array([mae['blocked'] - mae[chosen_name], *scores.mean(axis=(0, 2))])
    reps, draws = len(estimates['blocked']), cfg['bootstrap_draws']
    chunks = []
    for start in range(0, draws, 100):
        count = min(100, draws-start)
        query_idx = (rng.integers(per_class, size=(count, ways, per_class)) + np.arange(ways)[None, :, None] * per_class).reshape(count, query_count)
        task_idx = rng.integers(reps, size=(count, reps))
        freq = np.zeros((count, query_count))
        np.add.at(freq, (np.arange(count)[:, None], query_idx), 1 / query_count)
        curves = (freq @ relative.reshape(-1, query_count).T).reshape(count, tasks, len(grid))
        paired_curves = curves[np.arange(count)[:, None], task_idx, 1:]
        raw_error = np.abs(estimates['blocked'][task_idx, 1:] - paired_curves).mean((1, 2))
        new_error = np.abs(estimates[chosen_name][task_idx, 1:] - paired_curves).mean((1, 2))
        paired_scores = (freq @ scores.reshape(-1, query_count).T).reshape(count, tasks, 3)
        paired_scores = paired_scores[np.arange(count)[:, None], task_idx].mean(1)
        chunks.append(np.column_stack((raw_error - new_error, paired_scores)))
    bootstrap = np.concatenate(chunks)
    mean_fold = {name: value.mean(axis=0).tolist() for name, value in estimates.items()}
    report = dict(curve_mae=mae, contrast=contrast.tolist(), ci=np.percentile(bootstrap, [2.5, 97.5], axis=0).T.tolist(),
                  brier={name: risk[order, indexes].mean() for name, indexes in selected.items()},
                  accuracy_pct={name: correct[order, indexes].mean()*100 for name, indexes in selected.items()},
                  chosen_counts={name: np.bincount(indexes, minlength=len(grid)).tolist() for name, indexes in selected.items()},
                  risk_oracle=risk.mean(-1).min(1).mean(), true_curve=true_curve.mean(axis=0).tolist(),
                  fold_curves=mean_fold, expected_variance_gap=float((1/(cfg['groups_per_class']-1)-1/cfg['groups_per_class']) * panel['var'].mean()))
    return report, bootstrap


def analyze(fit, target, cfg, name, builder):
    grid = np.asarray(cfg['grid'])
    fixed = np.mean([full_scores(panel, grid)[1].mean(axis=(0, 2)) for panel in fit.values()], axis=0).argmin()
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    all_reports, draws = {}, []
    for domain, panel in target.items():
        all_reports[domain], values = evaluate_panel(panel, cfg, fixed, builder(panel, cfg, grid), name, rng)
        draws.append(values)
    pooled = np.mean([report['contrast'] for report in all_reports.values()], axis=0)
    pooled_ci = np.percentile(np.mean(draws, axis=0), [2.5, 97.5], axis=0).T
    relative_gain = float(pooled[0] / np.mean([report['curve_mae']['blocked'] for report in all_reports.values()]))
    each = np.array([report['contrast'] for report in all_reports.values()])
    h_risk = bool(relative_gain >= cfg['min_curve_relative_gain'] and (each[:, 0] > 0).all() and pooled_ci[0, 0] > 0)
    h_brier = bool((pooled[1:3] >= cfg['min_brier_gain']).all() and (each[:, 1:3] >= 0).all() and (pooled_ci[1:3, 0] > 0).all())
    h_acc = bool(each[:, 3].min() >= -cfg['max_accuracy_loss_pp'] and pooled_ci[3, 0] >= -cfg['max_accuracy_loss_pp'])
    return dict(method=name, passed=h_risk and h_brier and h_acc, gates=dict(curve=h_risk, selection=h_brier, accuracy=h_acc),
                fixed_weight=float(grid[fixed]), contrast_order=['curve_mae_decrease','brier_vs_blocked','brier_vs_fixed','accuracy_vs_fixed_pp'],
                pooled=pooled.tolist(), pooled_ci=pooled_ci.tolist(), relative_curve_mae_decrease=relative_gain, domains=all_reports)


def read_panel(path):
    with np.load(path) as data:
        cfg = json.loads(data['config'].item())
        model = data['model'].item()
        stage = data['stage'].item()
        sha = data['manifest_sha'].item()
        panels = {domain: data_panel(data, domain, cfg) for domain in DOMAINS}
    return panels, cfg, model, stage, sha


def main():
    fit, cfg, model, fit_stage, fit_sha = read_panel(sys.argv[1])
    heldout, cfg_target, model_target, stage, target_sha = read_panel(sys.argv[2])
    assert model == model_target and cfg == cfg_target and fit_stage == 'fit' and stage in ('dev', 'gate')
    result = analyze(fit, heldout, cfg, 'v1', v1_estimators)
    result.update(model=model, stage=stage, fit_sha=fit_sha, target_sha=target_sha)
    print(json.dumps(result, indent=2))
    if len(sys.argv) > 3:
        with Path(sys.argv[3]).open('x') as result_file:
            json.dump(result, result_file, indent=2)


if __name__ == '__main__':
    main()
