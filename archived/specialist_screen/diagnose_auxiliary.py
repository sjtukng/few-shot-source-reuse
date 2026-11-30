"""Summarize class recall and confusion for the recorded R08 auxiliary scores."""

import json
import sys
from pathlib import Path

import numpy as np


def main(root):
    sys.path.insert(0, str(root))
    from evaluate_external import load
    from gbcf import data_panel

    config = json.loads((root / 'config.json').read_text())
    report = {}
    for tag in ('b32', *config['candidate_order']):
        scores = load(root / tag / 'target_fit.npz')
        labels = scores['chest_target']
        classes = scores['chest_classes'].tolist()
        predicted = data_panel(scores, 'chest', config)['query_vis'].argmax(-1)
        confusion = np.asarray([
            (predicted[:, labels == label, None] == np.arange(len(classes))).mean((0, 1)) * 100
            for label in range(len(classes))
        ])
        report[tag] = {'class_order': classes, 'confusion_pct': confusion.tolist(),
                       'predicted_share_pct': confusion.mean(0).tolist()}
    return report


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1]).resolve()), indent=2))
