"""Counterfactual test: round-1 checkpoints on a test set with history-matched authentic images.

Each authentic test image gets the compression history of a tampered one
(src.pipeline.history_prequality: re-saved as JPEG at ~q93 with the tampered
images' JPEG share, else kept as stored); then the model's own protocol is
applied (re-encoding at the hashed quality under ``norm``). Tampered images
are unchanged. If a model separates classes by compression history, its
false-positive rate on authentic images rises and its AUC falls.

Writes results/history_eval/<protocol>/<tag>.json with per-image probabilities
on the original and on the history-matched test set.

Usage: python scripts/eval_history.py [--protocols random_raw grouped_norm ...]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from run_protocol import build_model, metrics, predict_proba  # noqa: E402
from src.pipeline import eval_tensor, history_prequality, load_splits  # noqa: E402

OUT = ROOT / 'results' / 'history_eval'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocols', nargs='+', default=['random_raw', 'grouped_raw', 'random_norm', 'grouped_norm'])
    ap.add_argument('--num-workers', type=int, default=16)
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for protocol in args.protocols:
        splits = load_splits(protocol)
        test = splits['test']
        y = np.array([l for _p, l in test])
        resaved = [history_prequality(p, l) is not None for p, l in test]
        for ckpt in sorted((ROOT / 'models' / 'protocols' / protocol).glob('*.pth')):
            out = OUT / protocol / f'{ckpt.stem}.json'
            if out.exists():
                continue
            model_name, inp = ckpt.stem.rsplit('_s', 1)[0].rsplit('_', 1)
            use_ela = inp == 'ela'
            model = build_model(model_name, pretrained=False)
            model.load_state_dict(torch.load(ckpt, map_location='cpu'))
            model.to(device)
            p_orig = predict_proba(model, eval_tensor(protocol, 'test', test, use_ela, None, args.num_workers), device)
            p_hist = predict_proba(model, eval_tensor(protocol, 'test', test, use_ela, None, args.num_workers,
                                                      history=True), device)
            res = {'protocol': protocol, 'tag': ckpt.stem, 'model': model_name, 'input': inp,
                   'original': metrics(y, p_orig), 'history_matched': metrics(y, p_hist),
                   'authentic_resaved': resaved, 'test_files': [p.name for p, _ in test],
                   'test_labels': y.tolist(), 'p_original': np.round(p_orig, 5).tolist(),
                   'p_history': np.round(p_hist, 5).tolist()}
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res))
            print(f"{protocol} {ckpt.stem}: AUC {res['original']['roc_auc']:.3f} -> {res['history_matched']['roc_auc']:.3f}, "
                  f"acc {res['original']['accuracy']:.3f} -> {res['history_matched']['accuracy']:.3f}", flush=True)


if __name__ == '__main__':
    main()
