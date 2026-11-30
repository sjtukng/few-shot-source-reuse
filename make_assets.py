import json
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def ci(effect, interval, digits):
    point, low, high = (round(value,digits)+0.0 for value in (effect,*interval))
    return f'{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]'


def table(caption, label, layout, columns, body):
    row_end = r' \\'
    return '\n'.join([
        r'\begin{table}[tbp]',r'\centering',r'\small',r'\setlength{\tabcolsep}{4pt}',
        r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{'+layout+'}',r'\toprule',
        ' & '.join(columns)+row_end,r'\midrule',*[' & '.join(row)+row_end for row in body],
        r'\bottomrule',r'\end{tabular}',r'\end{table}','',
    ])


def records(root, panels):
    values = []
    for panel in panels:
        for source in panel['results']:
            outcome = read(root/'evidence'/source)
            formal = outcome['formal']
            domain = formal['domains'][panel['domain']]
            effects = dict(zip(formal['columns'],zip(domain['contrasts'],domain['ci'])))
            model = outcome['model'].replace(' visual','')
            excess = effects['matched_leakage_excess_pp']
            improvement = effects['brier_vs_ordinary_strata']
            values.append(dict(panel=panel['name'],model=model,excess=excess,improvement=improvement,
                               top1=domain['top1_pct'],absolute=domain['curve_mae'],
                               centred=domain['diagnostics']['centered_curve_mae'],
                               external=outcome.get('matched',{}).get('external_pp')))
    return values


def write_tables(root, panels, values):
    overview = [[panel['name'],panel['origin'],str(panel['test_support']),str(panel['fit_support']),str(panel['test_query'])]
                for panel in panels]
    protocol = table('External panels. Support counts are distinct recorded origins drawn across the 64 episodes. Each role has 240 query origins.',
                     'tab:panels','llrrr',('Panel','Origin key','Test support','Assist support','Test query'),overview)
    body = []
    risks = []
    for row in values:
        query = row['external']
        if query is None:
            continue
        absolute, centred = row['absolute'],row['centred']
        body.append([row['panel'],row['model'],f"{row['top1']:.2f}",ci(*row['excess'],2),
                     ci(query['point'],query['ci'],2)])
        risks.append([row['panel'],row['model'],f"{absolute['ordinary']:.3f} / {absolute['transport']:.3f}",
                      f'{centred[0]:.3f} / {centred[1]:.3f}',ci(*row['improvement'],4)])
    matched = table('Follow-up validation effects. The excess subtracts the effect of the matched support substitution on new origins. All accuracy quantities are in percentage points or percent.',
                    'tab:matched_followup','llrrr',('Panel','Encoder','Top-1','Excess [95\\% CI]','Query effect [95\\% CI]'),body)
    estimates = table('Follow-up risk estimates and selected-policy scores. Both MAE columns list held-group then transport. A positive Brier difference favours transport over the same-strata held-group control.',
                      'tab:followup','llrrr',('Panel','Encoder','MAE','Centred MAE','Brier gain [95\\% CI]'),risks)
    (root/'panel_table.tex').write_text(protocol,encoding='utf-8')
    (root/'followup_tables.tex').write_text(matched+'\n'+estimates,encoding='utf-8')


def plot(root, values):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(7.2,4.0),sharey=True,gridspec_kw={'wspace':0.26})
    labels = [f"{row['panel']} · {row['model']}" for row in values]
    for ax,key,label in zip(axes,('excess','improvement'),('Excess validation gain (pp)','Brier improvement')):
        ax.axvline(0,color='#a3aab0',linewidth=0.8,linestyle='--',zorder=0)
        ax.grid(axis='x',color='#eaedf0',linewidth=0.6)
        for y,row in enumerate(values):
            value,(lo,hi) = row[key]
            color = '#18634d' if row['panel']=='COCO' else '#265778'
            ax.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt='o',color=color,markersize=3.4,
                        elinewidth=1.1,capsize=2.1)
        ax.set_xlabel(label)
        ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0)
    axes[0].set_yticks(list(range(len(labels))),labels)
    axes[0].set_ylim(len(labels)-0.45,-0.55)
    fig.subplots_adjust(left=0.34,right=0.985,bottom=0.13,top=0.985)
    fig.savefig(root/'effect_intervals.pdf')
    plt.close(fig)


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    panels = read(folder/'evidence'/'panels.json')
    results = records(folder,panels)
    write_tables(folder,panels,results)
    if '--figure' in sys.argv:
        plot(folder,results)
