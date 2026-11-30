import json
import sys
from pathlib import Path

import numpy as np

from gbcf import data_panel, packet_probability
from group_risk import DESCRIPTORS, POLICIES, posteriors, sample_loss
from stratified import conditional, fixed_policy, learn_profiles, paired_intervals, transfer, unpack


def at_budget(blob, domain, cfg, groups):
    if groups == cfg['groups_per_class']:
        return blob, cfg
    count = groups*cfg['ways']*cfg['views_per_group']
    view = dict(blob)
    for key, part in [('support_cos', (slice(None),slice(count),slice(groups))),
                      ('query_cos',(slice(None),slice(None),slice(groups))),
                      ('support_text',(slice(None),slice(count)))]:
        view[domain+'_'+key] = blob[domain+'_'+key][part]
    return view, dict(cfg, groups_per_class=groups)


def confidence_split(raw, domain, cfg):
    base = data_panel(raw, domain, cfg)
    support, query = base['val_vis'], base['query_vis']
    score_support, score_query = support.max(-1), query.max(-1)
    threshold = np.median(score_support,axis=1)
    low_support, low_query = score_support <= threshold[:,None], score_query <= threshold[:,None]
    curve_support = sample_loss(posteriors(support),base['val_y'])
    curve_query = sample_loss(posteriors(query),base['query_y'])
    text_support = sample_loss(base['val_text'],base['val_y'])[:,None]
    text_query = sample_loss(base['query_text'],base['query_y'])[:,None]
    disagreement = np.log(np.maximum(base['var'].mean(1),1e-12))
    records = []
    for support_mask, query_mask in ((low_support,low_query),(~low_support,~low_query)):
        support_curve = conditional(curve_support,support_mask)
        records.append(dict(fold=support_curve,fold_rel=support_curve-conditional(text_support,support_mask),
                            query_rel=conditional(curve_query-text_query,query_mask),
                            profile=np.column_stack([disagreement,support_curve[:,DESCRIPTORS],threshold]),
                            test_mask=query_mask,fit_weight=support_mask.mean(-1)))
    return dict(parts=records,true=curve_query)


def chosen_risk(panel, profiles):
    return [transfer(part, bank) for part,bank in zip(panel['parts'],profiles)]


def risk_diagonal(panel, surfaces):
    return sum(part['fit_weight'][:,None]*surface for part,surface in zip(panel['parts'],surfaces))


def eval_policies(test, indexes):
    tasks = np.arange(len(test['true']))
    return sum(part['test_mask']*test['true'][tasks,choice] for part,choice in zip(test['parts'],indexes))


def min_distance(current, source):
    distances = []
    for part,(features,_,scale) in zip(current['parts'],source):
        near = ((part['profile'][:,None]-features[None])/scale)**2
        distance = near[:,:,0]/.4**2 + near[:,:,1:].mean(-1)/.5**2
        distances.append(distance.min(axis=1))
    return np.asarray(distances)


def paired_holdouts(raw, domain, cfg):
    ways = cfg['ways']
    groups = cfg['groups_per_class']
    support, query = (raw[domain+'_'+name].astype(float) for name in ('support_cos','query_cos'))
    cols = np.arange(groups*ways*2).reshape(groups,ways,2)
    val_y = np.arange(ways)
    query_y = raw[domain+'_target']
    gain_val, gain_query = [], []
    for held in range(groups):
        next_group = (held+1)%groups
        others = [index for index in range(groups) if index not in (held,next_group)]
        for view in range(2):
            validation = support[:,cols[held,:,view]]
            pair = []
            for tensor, truth in ((validation,val_y),(query,query_y)):
                shared = packet_probability(tensor[:,:,others], cfg['visual_temperature']).sum(2)
                scores = [shared+packet_probability(tensor[:,:,slot,:,1-view:2-view], cfg['visual_temperature'])
                          for slot in (held,next_group)]
                pair.append(100*((scores[0].argmax(-1)==truth).astype(float)-(scores[1].argmax(-1)==truth)))
            gain_val.append(pair[0].mean(1))
            gain_query.append(pair[1])
    held = np.mean(gain_val,0)
    fresh = np.mean(gain_query,0)
    return held, fresh


def load_panel(raw, domain, config, groups):
    active, cfg = at_budget(raw,domain,config,groups)
    return unpack(active,domain,cfg), confidence_split(active,domain,cfg)


def analyze(source_raw, fit_raw, test_raw, groups):
    cfg_source = json.loads(source_raw['config'].item())
    cfg_test = json.loads(test_raw['design'].item())
    assert cfg_source['ways'] == cfg_test['ways'] and cfg_source['views_per_group'] == cfg_test['views_per_group'] == 2
    origin = {label:load_panel(source_raw,label,cfg_source,groups) for label in ('plant','dota')}
    origin_group = {name:value[0] for name,value in origin.items()}
    origin_peak = {name:value[1] for name,value in origin.items()}
    all_origin_profiles = learn_profiles(origin_group)
    all_peak_profiles = learn_profiles(origin_peak)
    origin_fixed = fixed_policy(origin_group)
    counter = np.random.default_rng(cfg_test['bootstrap_seed']+groups)
    by_domain, draws = {}, []
    supported = list(test_raw['domains'])
    assert supported == list(fit_raw['domains'])
    for domain in supported:
        panel, confidence = load_panel(test_raw,domain,cfg_test,groups)
        assisted, _ = load_panel(fit_raw,domain,cfg_test,groups)
        target_cv = chosen_risk(panel,learn_profiles({domain:assisted}))
        source_cv = chosen_risk(panel,all_origin_profiles)
        peak_cv = chosen_risk(confidence,all_peak_profiles)
        diag = risk_diagonal(panel,source_cv)
        tied = diag.argmin(1)
        coarse = panel['fold'].argmin(1)
        num_tasks = len(panel['fold'])
        local_fixed = fixed_policy({domain:assisted})
        choices = dict(transport=[curve.argmin(1) for curve in source_cv],
                       ordinary_strata=[part['fold'].argmin(1) for part in panel['parts']],ordinary_coarse=[coarse,coarse],
                       source_fixed=[np.full(num_tasks,index) for index in origin_fixed],tied=[tied,tied],
                       target_fixed=[np.full(num_tasks,index) for index in local_fixed],
                       target_transport=[curve.argmin(1) for curve in target_cv])
        values = {name:eval_policies(panel,picks) for name,picks in choices.items()}
        peak_choice = [curve.argmin(1) for curve in peak_cv]
        values['confidence_transport'] = eval_policies(confidence,peak_choice)
        tasks = np.arange(num_tasks)
        ranks = {name:sum(part['test_mask'] & panel['hits'][tasks,pick] for part,pick in zip(panel['parts'],picks))
                 for name,picks in choices.items()}
        assert all(np.array_equal(hit,ranks['transport']) for hit in ranks.values())
        gap = values['ordinary_strata']-values['target_transport']
        effects = [values[name]-values['transport'] for name in ('ordinary_coarse','ordinary_strata','source_fixed','confidence_transport','tied')]
        effects.extend([values['target_fixed']-values['target_transport'],gap,values['transport']-values['target_fixed']])
        diagnostics = {}
        if groups == 4:
            held_delta,fresh_delta = paired_holdouts(test_raw,domain,cfg_test)
            effects.append(held_delta[:,None]-fresh_delta)
            diagnostics.update(leaky_support_gain_pp=float(held_delta.mean()),leaky_external_gain_pp=float(fresh_delta.mean()))
        outcome = np.stack(effects,axis=1)
        empirical = panel['ref'].mean(-1)
        mae_old = np.abs(panel['fold_rel']-empirical).mean()
        mae_new = np.abs(diag-empirical).mean()
        q = int(test_raw[domain+'_queries_per_class'])
        sampled = paired_intervals(dict(cfg_test,queries_per_class=q),diag,panel['fold_rel'],panel['ref'],outcome,counter)
        draws.append(sampled)
        diagnostics.update(median_nearest_reference_distance=float(np.median(min_distance(panel,all_origin_profiles))),
                           percent_high_test=float(100*panel['parts'][1]['test_mask'].mean()),
                           centered_curve_mae=[float(np.abs((risk-risk[:,:1])-(empirical-empirical[:,:1])).mean())
                                               for risk in (panel['fold_rel'],diag)])
        by_domain[domain] = dict(queries_per_class=q,classes=test_raw[domain+'_classes'].tolist(),
                                 curve_mae=dict(ordinary=mae_old,transport=mae_new,assisted=np.abs(risk_diagonal(panel,target_cv)-empirical).mean()),
                                 brier={name:array.mean() for name,array in values.items()},top1_pct=100*ranks['transport'].mean(),
                                 contrasts=[float(mae_old-mae_new),*outcome.mean((0,2))],ci=np.percentile(sampled,[2.5,97.5],axis=0).T.tolist(),
                                 diagnostics=diagnostics, policies={name:[index.tolist() for index in picks] for name,picks in choices.items()})
    columns = ['curve_mae_gain','brier_vs_ordinary_coarse','brier_vs_ordinary_strata','brier_vs_source_fixed','brier_vs_confidence',
               'brier_vs_tied','target_assisted_vs_target_fixed','target_assisted_vs_ordinary_strata','target_fixed_vs_source_transport']
    if groups == 4:
        columns.append('matched_leakage_excess_pp')
    points = np.asarray([domain['contrasts'] for domain in by_domain.values()])
    pooled = points.mean(0)
    ci = np.percentile(np.mean(draws,axis=0),[2.5,97.5],axis=0).T
    relative = pooled[0]/np.mean([domain['curve_mae']['ordinary'] for domain in by_domain.values()])
    primary_mae = bool(relative>=cfg_test['min_curve_relative_gain'] and (points[:,0]>0).all() and ci[0,0]>0)
    primary_brier = bool((pooled[1:4]>=cfg_test['min_brier_gain']).all() and (points[:,1:4]>=0).all() and (ci[1:4,0]>0).all())
    return dict(groups=groups,views=2,columns=columns,pooled=pooled.tolist(),pooled_ci=ci.tolist(),
                relative_curve_mae_reduction=float(relative),gates=dict(curve=primary_mae,selection=primary_brier,top1_unchanged=True),
                passes_confirmatory=primary_mae and primary_brier,domains=by_domain)


def load(path):
    with np.load(path) as source:
        return {name:source[name] for name in source.files}


if __name__ == '__main__':
    source,assisted,test = (load(name) for name in sys.argv[1:4])
    assert test['stage'].item() == 'test' and assisted['stage'].item() == 'target_fit' and source['stage'].item() == 'fit'
    assert source['model'].item() == assisted['model'].item() == test['model'].item() and len(test['domains']) >= 2
    report = dict(model=test['model'].item(),source_manifest=source['manifest_sha'].item(),target_fit_manifest=assisted['manifest_sha'].item(),
                  test_manifest=test['manifest_sha'].item(),formal=analyze(source,assisted,test,4),sensitivity=analyze(source,assisted,test,3))
    with Path(sys.argv[4]).open('x') as handle:
        json.dump(report,handle,indent=2)
    for key in ('formal','sensitivity'):
        stats = report[key]
        print(report['model'],key,'passed:',stats['passes_confirmatory'],'Brier/MAE:*',stats['pooled'],'intervals',stats['pooled_ci'],flush=True)
