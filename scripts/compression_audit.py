"""Audit of the two CASIA2 shortcuts: compression history and shared source images.

Writes results/compression_audit.json with

* ``composition``: class x stored compression (format and estimated JPEG quality);
* ``leakage``: test/val images that share a source image with training, for the
  random and the grouped split;
* ``metadata_baseline``: a depth-3 decision tree that sees only the file's
  compression (is it JPEG, and at which quality) and never a pixel;
* ``global_ela_probe``: logistic regression on five global statistics of the
  un-normalized ELA residual (mean, std, 50/90/99th percentile of
  |x - JPEG90(x)|), with images as stored and after label-independent
  re-encoding (the ``norm`` protocols).

Usage: python scripts/compression_audit.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.casia2_meta import compression_table, leakage_report  # noqa: E402
from src.pipeline import hashed_quality, split_indices  # noqa: E402
from src.preprocessing import collect_casia2_samples  # noqa: E402
from utils.ela import jpeg_roundtrip  # noqa: E402

OUT = ROOT / 'results' / 'compression_audit.json'


def quality_bin(info: dict) -> str:
    if info['compression'] != 'jpeg':
        return f"{info['format']} (uncompressed)"
    q = info['quality']
    if q <= 84:
        return 'jpeg q<=84'
    if q <= 92:
        return 'jpeg q85-92'
    if q <= 94:
        return 'jpeg q93-94'
    return 'jpeg q>=95'


def scores(y, p) -> dict:
    pred = (p >= 0.5).astype(int)
    return {'accuracy': round(accuracy_score(y, pred), 4),
            'balanced_accuracy': round(balanced_accuracy_score(y, pred), 4),
            'roc_auc': round(roc_auc_score(y, p), 4)}


def ela_stats(path: Path, quality: int | None) -> list[float]:
    with Image.open(path) as im:
        x = im.convert('RGB')
    if quality is not None:
        x = jpeg_roundtrip(x, quality)
    a = np.asarray(x, dtype=np.int16)
    d = np.abs(a - np.asarray(jpeg_roundtrip(x, 90), dtype=np.int16)).mean(axis=2)
    return [float(d.mean()), float(d.std()), *np.percentile(d, [50, 90, 99]).tolist()]


def main():
    samples = collect_casia2_samples()
    y = np.array([l for _p, l in samples])
    info = compression_table(samples)
    out: dict = {}

    comp = Counter((('authentic', 'tampered')[l], quality_bin(i)) for (_p, l), i in zip(samples, info))
    out['composition'] = {f'{c} | {b}': n for (c, b), n in sorted(comp.items())}
    out['composition_exact'] = {
        cls: dict(Counter(f"{i['format']}-q{i['quality']}" if i['quality'] else f"{i['format']}-{i['compression']}"
                          for (_p, l), i in zip(samples, info) if l == k).most_common())
        for k, cls in enumerate(('authentic', 'tampered'))}

    is_jpeg = np.array([i['compression'] == 'jpeg' for i in info], dtype=float)
    quality = np.array([i['quality'] or 0 for i in info], dtype=float)
    meta_x = np.stack([is_jpeg, quality], 1)

    splits = {name: split_indices(samples, name) for name in ('random', 'grouped')}
    out['leakage'], out['metadata_baseline'] = {}, {}
    for name, (tr, va, te) in splits.items():
        out['leakage'][name] = {'test_vs_train': leakage_report(samples, tr, te),
                                'val_vs_train': leakage_report(samples, tr, va),
                                'sizes': {'train': len(tr), 'val': len(va), 'test': len(te),
                                          'dropped': len(samples) - len(tr) - len(va) - len(te)},
                                'tampered_share': {'train': round(y[tr].mean(), 4), 'val': round(y[va].mean(), 4),
                                                   'test': round(y[te].mean(), 4)}}
        tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(meta_x[tr], y[tr])
        out['metadata_baseline'][name] = {
            'test': scores(y[te], tree.predict_proba(meta_x[te])[:, 1]),
            'majority_class_accuracy': round(max(y[te].mean(), 1 - y[te].mean()), 4),
            'rules': export_text(tree, feature_names=['is_jpeg', 'jpeg_quality']),
        }
        print(name, 'metadata-only tree:', out['metadata_baseline'][name]['test'], flush=True)

    out['global_ela_probe'] = {}
    for norm in (False, True):
        # train images use the first training variant's quality, evaluation images the hashed one
        qualities_eval = [hashed_quality(p) if norm else None for p, _ in samples]
        qualities_train = [hashed_quality(p, salt='train0:') if norm else None for p, _ in samples]
        feats_eval = np.array(Parallel(n_jobs=24)(delayed(ela_stats)(p, q) for (p, _), q in zip(samples, qualities_eval)))
        feats_train = feats_eval if not norm else np.array(
            Parallel(n_jobs=24)(delayed(ela_stats)(p, q) for (p, _), q in zip(samples, qualities_train)))
        for name, (tr, _va, te) in splits.items():
            probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            probe.fit(feats_train[tr], y[tr])
            key = f"{name}_{'norm' if norm else 'raw'}"
            out['global_ela_probe'][key] = scores(y[te], probe.predict_proba(feats_eval[te])[:, 1])
            print('global ELA probe', key, out['global_ela_probe'][key], flush=True)
        if not norm:
            out['global_ela_mean_by_group'] = {}
            groups = [f"{('authentic', 'tampered')[l]} | {quality_bin(i)}" for (_p, l), i in zip(samples, info)]
            for g in sorted(set(groups)):
                m = np.array([gg == g for gg in groups])
                out['global_ela_mean_by_group'][g] = {'n': int(m.sum()),
                                                      'mean_abs_residual': round(float(feats_eval[m, 0].mean()), 3)}

    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ('composition', 'leakage', 'global_ela_mean_by_group')}, indent=1))
    print(f'saved {OUT}')


if __name__ == '__main__':
    main()
