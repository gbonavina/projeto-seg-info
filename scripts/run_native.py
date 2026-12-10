"""Round 2: native-resolution training under a protocol (default grouped_hist).

Differences from scripts/run_protocol.py (round 1), all fixed before seeing any
test result:

* no resizing: 256x384 crops at the stored resolution, tiled evaluation with
  the probability averaged over an image's tiles (src/native.py);
* a fresh JPEG quality every epoch under ``norm`` (not 5 fixed variants);
* 15 epochs instead of 10 (the checkpoint with the lowest validation loss is kept);
* ViT fine-tuned end to end (all 12 blocks, positional embeddings resized to
  the 16x24 patch grid) instead of its last 4 blocks;
* the decision threshold is also chosen on validation (maximum balanced
  accuracy) and reported next to the default 0.5.

Usage: python scripts/run_native.py --model vit --input ela --seed 0 [--protocol grouped_norm]
Writes results/native/<protocol>/<model>_<input>_s<seed>.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from run_protocol import SWEEP, build_model, make_optim, metrics  # noqa: E402
from src.native import NativeEval, NativeTrain, collate_tiles  # noqa: E402
from src.pipeline import PROTOCOLS, load_splits, protocol_parts, uses_history  # noqa: E402
from src.preprocessing import StratifiedBatchSampler  # noqa: E402
from src.vit_model import ViTAnySize  # noqa: E402

RESULTS = ROOT / 'results' / 'native'
CKPTS = ROOT / 'models' / 'native'


def make_model(name):
    if name == 'vit':
        return ViTAnySize(n_classes=2, pretrained=True, trainable_blocks=12)
    return build_model(name)


@torch.no_grad()
def predict(model, dataset, device, workers, tile_batch=96):
    model.eval()
    loader = DataLoader(dataset, batch_size=16, num_workers=workers, collate_fn=collate_tiles)
    out = np.zeros(len(dataset))
    k = 0
    for x, y, owner in loader:
        probs = []
        for i in range(0, len(x), tile_batch):
            xb = x[i:i + tile_batch].to(device, non_blocking=True).float().div_(255)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                probs.append(torch.softmax(model(xb).float(), 1)[:, 1].cpu())
        probs = torch.cat(probs)
        per_image = torch.zeros(len(y)).index_add_(0, owner, probs) / torch.bincount(owner, minlength=len(y))
        out[k:k + len(y)] = per_image.numpy()
        k += len(y)
    return out


def best_threshold(y, p):
    cands = np.unique(np.round(p, 4))
    scores = [balanced_accuracy_score(y, p >= t) for t in cands]
    return float(cands[int(np.argmax(scores))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', default='grouped_hist', choices=sorted(PROTOCOLS))
    ap.add_argument('--model', required=True, choices=('cnn', 'resnet18', 'resnet18_pt', 'vit'))
    ap.add_argument('--input', required=True, choices=('rgb', 'ela'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--cpu-threads', type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _split, norm = protocol_parts(args.protocol)
    use_ela = args.input == 'ela'
    tag = f'{args.model}_{args.input}_s{args.seed}'
    out = RESULTS / args.protocol / f'{tag}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    logf = open(out.with_suffix('.log'), 'w')

    def log(msg):
        line = f'[native {args.protocol} {tag}] {msg}'
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    splits = load_splits(args.protocol)
    y_val = np.array([l for _p, l in splits['val']])
    y_test = np.array([l for _p, l in splits['test']])
    hist = uses_history(args.protocol)
    train = NativeTrain(splits['train'], use_ela, norm, history=hist)
    val = NativeEval(splits['val'], use_ela, norm, history=hist)

    model = make_model(args.model).to(device)
    sampler = StratifiedBatchSampler(train.labels, batch_size=32, shuffle=True, seed=args.seed)
    loader = DataLoader(train, batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                        persistent_workers=False)
    opt, sched, criterion, clip = make_optim(args.model, model, args.epochs, len(loader))
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    best = (float('inf'), None, -1)
    history = {k: [] for k in ('train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 'val_balanced_accuracy')}
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        tot, cor, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                o = model(x)
                loss = criterion(o, y)
            scaler.scale(loss).backward()
            if clip is not None:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            tot += loss.item() * len(y)
            cor += (o.argmax(1) == y).sum().item()
            n += len(y)
        p = np.clip(predict(model, val, device, args.workers), 1e-7, 1 - 1e-7)
        vloss = float(-np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p)))
        vacc = float(((p >= 0.5) == y_val).mean())
        vbal = float(balanced_accuracy_score(y_val, p >= 0.5))
        for k, v in zip(history, (tot / n, cor / n, vloss, vacc, vbal)):
            history[k].append(v)
        if vloss < best[0]:
            best = (vloss, copy.deepcopy(model.state_dict()), epoch)
        log(f'epoch {epoch + 1}/{args.epochs} train loss {tot / n:.4f} acc {cor / n:.4f} | '
            f'val loss {vloss:.4f} acc {vacc:.4f} bal {vbal:.4f} | {time.time() - start:.0f}s')
    model.load_state_dict(best[1])
    history['best_epoch'] = best[2] + 1
    CKPTS.joinpath(args.protocol).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CKPTS / args.protocol / f'{tag}.pth')

    p_val = predict(model, val, device, args.workers)
    thr = best_threshold(y_val, p_val)
    probs = {'protocol': predict(model, NativeEval(splits['test'], use_ela, norm, history=hist), device, args.workers)}
    probs['no_history' if hist else 'history'] = predict(
        model, NativeEval(splits['test'], use_ela, norm, history=not hist), device, args.workers)
    for q in SWEEP:
        probs[str(q)] = predict(model, NativeEval(splits['test'], use_ela, norm, quality=q, history=hist),
                                device, args.workers)
    test = metrics(y_test, probs['protocol'])
    test_thr = metrics(y_test, (probs['protocol'] >= thr).astype(float) * 0.5 + 0.25)
    test_thr['roc_auc'] = test['roc_auc']
    log(f'test {json.dumps({k: round(v, 4) for k, v in test.items() if isinstance(v, float)})}')
    log(f'test @val-threshold {thr:.4f} '
        f'{json.dumps({k: round(v, 4) for k, v in test_thr.items() if isinstance(v, float)})}')
    out.write_text(json.dumps({
        'round': 'native', 'protocol': args.protocol, 'model': args.model, 'input': args.input,
        'seed': args.seed, 'normalized': norm, 'checkpoint': None, 'epochs': args.epochs,
        'history': history, 'val_threshold': thr, 'test': test, 'test_at_val_threshold': test_thr,
        'sweep': {k: metrics(y_test, v) for k, v in probs.items() if k != 'protocol'},
        'test_files': [p.name for p, _ in splits['test']], 'test_labels': y_test.tolist(),
        'test_probs': {k: np.round(v, 5).tolist() for k, v in probs.items()},
        'val_probs': np.round(p_val, 5).tolist(),
    }))
    log(f'saved {out}')


if __name__ == '__main__':
    main()
