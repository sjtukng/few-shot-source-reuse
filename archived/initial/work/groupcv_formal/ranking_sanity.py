import sys
from pathlib import Path

import numpy as np

from evaluate_external import load


def run(root):
    for tag in ('b32','rn50'):
        raw = load(root/(tag+'_01')/'test.npz')
        for domain in raw['domains']:
            truth = raw[domain+'_target']
            scores = raw[domain+'_query_cos'].astype(float)
            text = raw[domain+'_query_text']
            modes = dict(text=text.argmax(-1),center=scores.mean(axis=(2,4)).argmax(-1),
                         nearest=scores.max(axis=(2,4)).argmax(-1))
            print(raw['model'].item(),domain,{name:round(100*(guess==truth).mean(),5) for name,guess in modes.items()})


if __name__ == '__main__':
    run(Path(sys.argv[1]))
