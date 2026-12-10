"""Aggregate results/protocols/*/*.json into tables for Experiment 03.

Writes results/protocols_summary.json and prints Markdown tables:

1. main: test metrics under each protocol, mean +- std over seeds, with a
   bootstrap 95% CI of ROC-AUC (test images resampled; probabilities averaged
   over seeds first);
2. sweep: accuracy / ROC-AUC when every test image is re-encoded at one fixed
   JPEG quality, and the *compression gap* (AUC on the protocol test minus the
   mean AUC over the fixed-quality sweep);
3. matched: the quality-matched subset, i.e. test images stored as JPEG at
   q93-94 in both classes (the only quality where both classes are common);
4. groups: accuracy per class x stored-compression group.

Usage: python scripts/protocol_report.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.casia2_meta import compression_table  # noqa: E402
from src.preprocessing import collect_casia2_samples  # noqa: E402

RES = ROOT / 'results' / 'protocols'
PROTOCOLS = ('random_raw', 'grouped_raw', 'random_norm', 'grouped_norm')
MODELS = ('cnn', 'resnet18', 'resnet18_pt', 'vit', 'rf')
INPUTS = ('rgb', 'ela', 'rgb+ela')
NAMES = {'cnn': 'Custom CNN', 'resnet18': 'ResNet-18 (scratch)', 'resnet18_pt': 'ResNet-18 (pretrained)',
         'vit': 'ViT-B/16 (pretrained)', 'rf': 'Random Forest'}
FIXED_Q = ['70', '80', '84', '90', '93', '95', '99']


def group_of(info, label):
    cls = ('authentic', 'tampered')[label]
    if info['compression'] != 'jpeg':
        return f'{cls} {info["format"]} uncompressed'
    q = info['quality']
    band = 'q<=84' if q <= 84 else 'q85-92' if q <= 92 else 'q93-94' if q <= 94 else 'q>=95'
    return f'{cls} jpeg {band}'


def fast_auc(y, p):
    """ROC-AUC as the Mann-Whitney U statistic (average ranks for ties); equals roc_auc_score."""
    from scipy.stats import rankdata
    r = rankdata(p)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_ci(y, p, n_boot=1000, seed=0):
    """Percentile bootstrap 95% CI of ROC-AUC, resampling test images."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(fast_auc(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def ms(values, digits=3):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {'mean': round(float(np.mean(values)), 4), 'std': round(float(np.std(values)), 4), 'n': len(values)}


def fmt(stat, digits=3):
    if stat is None:
        return '–'
    if stat['n'] == 1:
        return f"{stat['mean']:.{digits}f}"
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def main():
    samples = collect_casia2_samples()
    info = {p.name: i for (p, _l), i in zip(samples, compression_table(samples))}

    runs = defaultdict(list)
    for f in sorted(RES.glob('*/*.json')):
        r = json.loads(f.read_text())
        if r.get('checkpoint') and 'exp01' in f.stem:
            continue
        runs[(r['protocol'], r['model'], r['input'])].append(r)

    summary = {}
    for key, rs in sorted(runs.items()):
        y = np.array(rs[0]['test_labels'])
        files = rs[0]['test_files']
        assert all(r['test_files'] == files for r in rs)
        groups = np.array([group_of(info[n], l) for n, l in zip(files, y)])
        matched = np.array([info[n]['compression'] == 'jpeg' and info[n]['quality'] in (93, 94) for n in files])
        mean_p = np.mean([r['test_probs']['protocol'] for r in rs], axis=0)
        entry = {
            'seeds': [r['seed'] for r in rs],
            'test': {m: ms([r['test'][m] for r in rs]) for m in
                     ('accuracy', 'balanced_accuracy', 'roc_auc', 'f1', 'precision', 'recall', 'specificity')},
            'test_auc_ci_seed_mean': auc_ci(y, mean_p),
            'sweep': {q: {m: ms([r['sweep'][q][m] for r in rs]) for m in ('accuracy', 'roc_auc', 'recall', 'specificity')}
                      for q in ['stored', *FIXED_Q]},
            'compression_gap_auc': ms([r['test']['roc_auc'] - np.mean([r['sweep'][q]['roc_auc'] for q in FIXED_Q])
                                       for r in rs]),
            'matched': {
                'n_authentic': int(((y == 0) & matched).sum()), 'n_tampered': int(((y == 1) & matched).sum()),
                'roc_auc': ms([roc_auc_score(y[matched], np.array(r['test_probs']['protocol'])[matched]) for r in rs]),
                'balanced_accuracy': ms([balanced_accuracy_score(
                    y[matched], np.array(r['test_probs']['protocol'])[matched] >= 0.5) for r in rs]),
                'auc_ci_seed_mean': auc_ci(y[matched], mean_p[matched]),
            },
            'groups': {g: {'n': int((groups == g).sum()),
                           'accuracy': ms([float(((np.array(r['test_probs']['protocol']) >= 0.5) == y)[groups == g].mean())
                                           for r in rs])}
                       for g in sorted(set(groups))},
        }
        summary['|'.join(key)] = entry

    (ROOT / 'results' / 'protocols_summary.json').write_text(json.dumps(summary, indent=1))

    def rows(fn, protocols=PROTOCOLS):
        for model in MODELS:
            for inp in INPUTS:
                cells = [fn(summary.get(f'{p}|{model}|{inp}')) for p in protocols]
                if any(c != '–' for c in cells):
                    print(f'| {NAMES[model]} | {inp.upper()} | ' + ' | '.join(cells) + ' |')

    hdr = ' | '.join(PROTOCOLS)
    for metric in ('accuracy', 'balanced_accuracy', 'roc_auc'):
        print(f'\n### {metric} (test under each protocol)\n\n| Model | Input | {hdr} |\n|' + '---|' * 6)
        rows(lambda e, m=metric: fmt(e['test'][m]) if e else '–')
    print(f'\n### ROC-AUC 95% CI (seed-averaged probabilities)\n\n| Model | Input | {hdr} |\n|' + '---|' * 6)
    rows(lambda e: f"[{e['test_auc_ci_seed_mean'][0]:.3f}, {e['test_auc_ci_seed_mean'][1]:.3f}]" if e else '–')
    print(f'\n### compression gap (AUC protocol − mean AUC fixed-q sweep)\n\n| Model | Input | {hdr} |\n|' + '---|' * 6)
    rows(lambda e: fmt(e['compression_gap_auc']) if e else '–')
    print(f'\n### matched subset AUC (JPEG q93-94 both classes)\n\n| Model | Input | {hdr} |\n|' + '---|' * 6)
    rows(lambda e: fmt(e['matched']['roc_auc']) if e else '–')
    for p in PROTOCOLS:
        e = next((v for k, v in summary.items() if k.startswith(p + '|')), None)
        if e:
            print(f"matched subset size {p}: {e['matched']['n_authentic']} authentic, {e['matched']['n_tampered']} tampered")
    print('\n### sweep accuracy, random_raw vs grouped_norm\n')
    for p in ('random_raw', 'grouped_norm'):
        print(f'\n{p}\n\n| Model | Input | stored | ' + ' | '.join(f'q{q}' for q in FIXED_Q) + ' |\n|' + '---|' * 10)
        for model in MODELS:
            for inp in INPUTS:
                e = summary.get(f'{p}|{model}|{inp}')
                if e:
                    print(f'| {NAMES[model]} | {inp.upper()} | ' +
                          ' | '.join(f"{e['sweep'][q]['accuracy']['mean']:.3f}" for q in ['stored', *FIXED_Q]) + ' |')


if __name__ == '__main__':
    main()
