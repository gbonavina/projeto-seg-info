"""Random Forest on handcrafted descriptors (Experiment 02) under every protocol.

Descriptors (descriptors/extract_descriptors.py: channel stats, HSV, LBP, GLCM,
HOG) are computed on the same cached 224x224 views the networks get. Under the
``norm`` protocols the forest is trained on the first re-encoded training
variant. Three forests per protocol and seed: RGB, ELA, RGB + ELA.

Writes results/protocols/<protocol>/rf_<input>_s<seed>.json in the format of
scripts/run_protocol.py.

Usage: python scripts/rf_protocol.py [--protocols ...] [--seeds 0 1 2]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from descriptors.extract_descriptors import describe  # noqa: E402
from run_protocol import SWEEP, metrics  # noqa: E402
from src.pipeline import (PROTOCOLS, eval_tensor, load_splits, protocol_parts,  # noqa: E402
                          train_variants, uses_history)

FEAT_DIR = ROOT / 'data' / 'cache' / 'protocols' / 'descriptors'


def _describe_chunk(chunk):
    return np.stack([describe(Image.fromarray(img.permute(1, 2, 0).numpy())) for img in chunk])


def features(images, name, n_jobs):
    path = FEAT_DIR / f'{name}.npy'
    if path.exists():
        return np.load(path)
    chunks = [images[i:i + 256] for i in range(0, len(images), 256)]
    X = np.concatenate(Parallel(n_jobs=n_jobs)(delayed(_describe_chunk)(c) for c in chunks))
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, X.astype(np.float32))
    return X


def view_features(protocol, splits, use_ela, n_jobs):
    split, norm = protocol_parts(protocol)
    pre = split + ('_hist' if uses_history(protocol) else '')
    v = 'ela' if use_ela else 'rgb'
    proto_tag = 'hashq' if norm else 'stored'
    tr = train_variants(protocol, splits['train'], use_ela)[0]
    out = {'train': features(tr, f"{pre}_train_{v}_{'var0' if norm else 'stored'}", n_jobs),
           'protocol': features(eval_tensor(protocol, 'test', splits['test'], use_ela),
                                f'{pre}_test_{v}_{proto_tag}', n_jobs)}
    for hist in (False, True):
        out['history' if hist else 'no_history'] = features(
            eval_tensor(protocol, 'test', splits['test'], use_ela, None, history=hist),
            f"{split}{'_hist' if hist else ''}_test_{v}_{proto_tag}", n_jobs)
    for q in SWEEP:
        tag = 'stored' if q == 'stored' else f'q{q}'
        out[str(q)] = features(eval_tensor(protocol, 'test', splits['test'], use_ela, q),
                               f'{pre}_test_{v}_{tag}', n_jobs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocols', nargs='+', default=list(PROTOCOLS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--n-jobs', type=int, default=12)
    ap.add_argument('--force', action='store_true', help='refit even if the result JSON exists')
    args = ap.parse_args()

    for protocol in args.protocols:
        splits = load_splits(protocol)
        _split, norm = protocol_parts(protocol)
        y_tr = np.array([l for _p, l in splits['train']])
        y_te = np.array([l for _p, l in splits['test']])
        rgb = view_features(protocol, splits, False, args.n_jobs)
        ela = view_features(protocol, splits, True, args.n_jobs)
        sets = {'rgb': lambda k: rgb[k], 'ela': lambda k: ela[k],
                'rgb+ela': lambda k: np.concatenate([rgb[k], ela[k]], 1)}
        for seed in args.seeds:
            for inp, get in sets.items():
                out = ROOT / 'results' / 'protocols' / protocol / f'rf_{inp}_s{seed}.json'
                if out.exists() and not args.force:
                    continue
                rf = RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                            n_jobs=args.n_jobs, random_state=seed)
                rf.fit(get('train'), y_tr)
                probs = {k: rf.predict_proba(get(k))[:, 1]
                         for k in ['protocol', 'no_history', 'history', *map(str, SWEEP)]}
                test = metrics(y_te, probs['protocol'])
                print(protocol, inp, seed, {k: round(v, 4) for k, v in test.items() if isinstance(v, float)},
                      flush=True)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({
                    'protocol': protocol, 'model': 'rf', 'input': inp, 'seed': seed, 'normalized': norm,
                    'checkpoint': None, 'history': None, 'test': test,
                    'sweep': {k: metrics(y_te, v) for k, v in probs.items() if k != 'protocol'},
                    'test_files': [p.name for p, _ in splits['test']], 'test_labels': y_te.tolist(),
                    'test_probs': {k: np.round(v, 5).tolist() for k, v in probs.items()},
                    'n_features': int(get('train').shape[1]),
                }))


if __name__ == '__main__':
    main()
