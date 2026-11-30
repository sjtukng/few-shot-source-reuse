import json
import sys
from pathlib import Path


LABELS = {'chest':'ChestX', 'derm':'HAM10000'}


def number(value, places=5):
    return ('{:.'+str(places)+'f}').format(value)


def ci(value, interval, places=5):
    return '{} [{}, {}]'.format(number(value,places),*(number(limit,places) for limit in interval))


def make_table(label, caption, headers, rows, align):
    return '\n'.join([r'\begin{table}[tbp]',r'\centering',r'\small',r'\setlength{\tabcolsep}{4pt}',
                      r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{'+align+'}',r'\toprule',
                      ' & '.join(headers)+r' \\',r'\midrule',*[' & '.join(row)+r' \\' for row in rows],
                      r'\bottomrule',r'\end{tabular}',r'\end{table}','',''])


def matrix(data):
    leakage, brier, diagnosis = [], [], []
    for result in data:
        model = result['model']
        group = result['formal']
        leak = group['columns'].index('matched_leakage_excess_pp')
        for domain, item in group['domains'].items():
            name = LABELS[domain]
            matched = item['diagnostics']
            leakage.append([model,name,number(matched['leaky_support_gain_pp'],2),number(matched['leaky_external_gain_pp'],2),
                            ci(item['contrasts'][leak],item['ci'][leak],2)])
            choose = ('ordinary_strata','source_fixed','transport','target_fixed','target_transport')
            brier.append([model,name,*[number(item['brier'][key],4) for key in choose]])
            diagnosis.append([model,name,*[number(item['curve_mae'][key],4) for key in ('ordinary','transport','assisted')],
                              ' / '.join(number(value,4) for value in matched['centered_curve_mae'])])
    contrasts = []
    for key, rename in [('curve_mae_gain','Risk MAE, vs. held-group'),('brier_vs_ordinary_coarse','Brier, vs. task-level held-group'),
                        ('brier_vs_ordinary_strata','Brier, vs. stratified held-group'),('brier_vs_source_fixed','Brier, vs. source-fixed'),
                        ('brier_vs_confidence','Brier, vs. confidence split'),('brier_vs_tied','Brier, vs. tied policies'),
                        ('target_assisted_vs_target_fixed','Target-assist Brier, vs. target-fixed')]:
        entries = [rename]
        for result in data:
            group = result['formal']
            pos = group['columns'].index(key)
            entries.append(ci(group['pooled'][pos],group['pooled_ci'][pos],4))
        contrasts.append(entries)
    return (make_table('tab:leak','Matched holdouts: the effect of retaining a validation example\'s acquisition (percentage points). Excess is the difference between the support and external effects; paired 95\% intervals are in brackets.',
                       ['Backbone','Domain','Support gain','External gain','Excess [95\% CI]'],leakage,'llrrr')+
            make_table('tab:brier','External probability calibration. Multiclass Brier score; lower is better. The two target-assisted columns use the same extra target labels.',
                       ['Backbone','Domain',r'\shortstack{Stratified\\held-group}',r'\shortstack{Source-\\fixed}',
                        r'\shortstack{Source\\transport}',r'\shortstack{Target-\\fixed}',r'\shortstack{Target\\transport}'],brier,'llrrrrr')+
            make_table('tab:effects','Domain-equally pooled gains of source transport against controls unless marked target-assist. Positive is an improvement over the specified baseline. Paired 95\% intervals.',
                       ['Effect (gain)','ViT-B/32','RN50'],contrasts,'lrr')+
            make_table('tab:mae','External risk-curve MAE. The centred diagnostic re-anchors both curves at the identity calibrator; it does not change policy selection.',
                       ['Backbone','Domain','Held-group','Source transport','Target-assisted','Centred: held / source'],diagnosis,'llrrrr'))


if __name__ == '__main__':
    location = Path(sys.argv[1])
    before = [json.loads((location/(tag+'_01')/'formal.json').read_text()) for tag in ('b32','rn50')]
    with Path(sys.argv[2]).open('x',encoding='utf-8') as result:
        result.write(matrix(before))
