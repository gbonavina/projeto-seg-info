"""Train and evaluate one model on CASIA2 under one protocol (see src/pipeline.py).

Usage:
    python scripts/run_protocol.py --prepare                      # render every cached view once
    python scripts/run_protocol.py --protocol grouped_norm --model vit --input ela --seed 0
    python scripts/run_protocol.py --protocol random_raw --model vit --input ela \
        --checkpoint models/best_vit_ela_model.pth                # evaluate an existing checkpoint

Models and recipes (the Experiment 01/02 recipes, 10 epochs, the checkpoint with
the lowest validation loss is evaluated):

    cnn          custom CNN 128-256-512      Adam 1e-3, wd 1e-5
    resnet18     ResNet-18 from scratch      Adam 1e-3, wd 1e-5
    resnet18_pt  ResNet-18 ImageNet weights  Adam 1e-4, wd 1e-5, ImageNet normalization
    vit          ViT-B/16 ImageNet weights   AdamW, warm-up + cosine, last 4 blocks trained

Every run writes results/protocols/<protocol>/<model>_<input>_s<seed>.json with
the training history, test metrics, and the per-image tampered probability on
the test set under the protocol and under each fixed re-encoding quality of
the counterfactual sweep (``SWEEP``).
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
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cnn_model import CNN  # noqa: E402
from src.pipeline import (PROTOCOLS, TensorViews, eval_tensor, load_splits,  # noqa: E402
                          protocol_parts, train_variants)
from src.preprocessing import StratifiedBatchSampler  # noqa: E402
from src.vit_model import ViTClassifier  # noqa: E402

SWEEP = ['stored', 70, 80, 84, 90, 93, 95, 99]
MODELS = ('cnn', 'resnet18', 'resnet18_pt', 'vit')
RESULTS_DIR = ROOT / 'results' / 'protocols'
CKPT_DIR = ROOT / 'models' / 'protocols'


class Normalized(nn.Module):
    """ImageNet mean/std normalization in front of a backbone that expects it."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    if name == 'cnn':
        return CNN(input_channel=3, output_channels=[128, 256, 512])
    if name == 'resnet18':
        net = resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net
    if name == 'resnet18_pt':
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, 2)
        return Normalized(net)
    if name == 'vit':
        return ViTClassifier(n_classes=2, pretrained=pretrained, trainable_blocks=4)
    raise ValueError(name)


def make_optim(name, model, epochs, steps_per_epoch):
    """Optimizer, per-step scheduler (or None) and training criterion of each recipe."""
    if name == 'vit':
        opt = torch.optim.AdamW(model._param_groups(lr=1e-3, backbone_lr=1e-5, weight_decay=0.05))
        total = epochs * steps_per_epoch
        warm = min(steps_per_epoch, total - 1)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warm),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total - warm, 1)),
        ], milestones=[warm])
        return opt, sched, nn.CrossEntropyLoss(label_smoothing=0.1), 1.0
    lr = 1e-4 if name == 'resnet18_pt' else 1e-3
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    return opt, None, nn.CrossEntropyLoss(), None


@torch.no_grad()
def predict_proba(model, images_u8: torch.Tensor, device, batch_size=128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(images_u8), batch_size):
        x = images_u8[i:i + batch_size].to(device, non_blocking=True).float().div_(255)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
            logits = model(x)
        out.append(torch.softmax(logits.float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def fit(name, model, train_ds, val_x, val_y, epochs, seed, device, log):
    model.to(device)
    sampler = StratifiedBatchSampler(train_ds.labels, batch_size=32, shuffle=True, seed=seed)
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0,
                        pin_memory=device == 'cuda')
    opt, sched, criterion, clip = make_optim(name, model, epochs, len(loader))
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    val_criterion = nn.CrossEntropyLoss()
    best = (float('inf'), None, -1)
    history = {k: [] for k in ('train_loss', 'train_accuracy', 'val_loss', 'val_accuracy')}
    for epoch in range(epochs):
        start = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        total, correct, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            if clip is not None:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            total += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        p = predict_proba(model, val_x, device)
        p_t = torch.from_numpy(np.stack([1 - p, p], 1)).clamp_min(1e-7)
        val_loss = val_criterion(p_t.log(), torch.as_tensor(val_y)).item()
        val_acc = float(((p >= 0.5) == val_y).mean())
        for k, v in (('train_loss', total / n), ('train_accuracy', correct / n),
                     ('val_loss', val_loss), ('val_accuracy', val_acc)):
            history[k].append(v)
        if val_loss < best[0]:
            best = (val_loss, copy.deepcopy(model.state_dict()), epoch)
        log(f'epoch {epoch + 1}/{epochs} train loss {total / n:.4f} acc {correct / n:.4f} | '
            f'val loss {val_loss:.4f} acc {val_acc:.4f} | {time.time() - start:.0f}s')
    model.load_state_dict(best[1])
    history['best_epoch'] = best[2] + 1
    return history


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pred = (p >= 0.5).astype(int)
    return {
        'accuracy': accuracy_score(y, pred),
        'balanced_accuracy': balanced_accuracy_score(y, pred),
        'precision': precision_score(y, pred, zero_division=0),
        'recall': recall_score(y, pred, zero_division=0),
        'specificity': float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
        'f1': f1_score(y, pred, zero_division=0),
        'roc_auc': roc_auc_score(y, p) if len(set(y)) == 2 else None,
        'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        'n': int(len(y)),
    }


def prepare(num_workers, protocols=None):
    """Render every view the runs read, so parallel runs never write the same cache file."""
    for protocol in protocols or PROTOCOLS:
        splits = load_splits(protocol)
        for use_ela in (False, True):
            train_variants(protocol, splits['train'], use_ela, num_workers)
            for split_name in ('val', 'test'):
                eval_tensor(protocol, split_name, splits[split_name], use_ela, None, num_workers)
            for hist in (False, True):
                eval_tensor(protocol, 'test', splits['test'], use_ela, None, num_workers, history=hist)
            for q in SWEEP:
                eval_tensor(protocol, 'test', splits['test'], use_ela, q, num_workers)
        print(f'{protocol}: ready', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--prepare-protocols', nargs='+', choices=sorted(PROTOCOLS))
    ap.add_argument('--protocol', choices=sorted(PROTOCOLS))
    ap.add_argument('--model', choices=MODELS)
    ap.add_argument('--input', choices=('rgb', 'ela'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--checkpoint', help='evaluate this state_dict instead of training')
    ap.add_argument('--tag', default=None, help='output name (default <model>_<input>_s<seed>)')
    ap.add_argument('--device', default=None)
    ap.add_argument('--num-workers', type=int, default=16)
    ap.add_argument('--cpu-threads', type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.cpu_threads)
    if args.prepare:
        prepare(args.num_workers, args.prepare_protocols)
        return
    if not (args.protocol and args.model and args.input):
        ap.error('--protocol, --model and --input are required')

    use_ela = args.input == 'ela'
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    tag = args.tag or f'{args.model}_{args.input}_s{args.seed}'
    out_path = RESULTS_DIR / args.protocol / f'{tag}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(out_path.with_suffix('.log'), 'w')

    def log(msg):
        line = f'[{args.protocol} {tag}] {msg}'
        print(line, flush=True)
        log_file.write(line + '\n')
        log_file.flush()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    splits = load_splits(args.protocol)
    _split, norm = protocol_parts(args.protocol)
    y_val = np.array([l for _p, l in splits['val']])
    y_test = np.array([l for _p, l in splits['test']])

    model = build_model(args.model, pretrained=args.checkpoint is None)
    history = None
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
        model.to(device)
        log(f'loaded {args.checkpoint}')
    else:
        train_ds = TensorViews(train_variants(args.protocol, splits['train'], use_ela, args.num_workers),
                               [l for _p, l in splits['train']], train=True)
        val_x = eval_tensor(args.protocol, 'val', splits['val'], use_ela, None, args.num_workers)
        log(f'train {len(train_ds)} ({len(train_ds.variants)} variant(s)), val {len(y_val)}, '
            f'test {len(y_test)}')
        history = fit(args.model, model, train_ds, val_x, y_val, args.epochs, args.seed, device, log)
        CKPT_DIR.joinpath(args.protocol).mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT_DIR / args.protocol / f'{tag}.pth')

    test_x = eval_tensor(args.protocol, 'test', splits['test'], use_ela, None, args.num_workers)
    probs = {'protocol': predict_proba(model, test_x, device)}
    for hist in (False, True):  # test with and without history-matched authentic images
        x = eval_tensor(args.protocol, 'test', splits['test'], use_ela, None, args.num_workers, history=hist)
        probs['history' if hist else 'no_history'] = predict_proba(model, x, device)
    for q in SWEEP:
        x = eval_tensor(args.protocol, 'test', splits['test'], use_ela, q, args.num_workers)
        probs[str(q)] = predict_proba(model, x, device)
    test = metrics(y_test, probs['protocol'])
    log('test ' + json.dumps({k: round(v, 4) for k, v in test.items() if isinstance(v, float)}))
    sweep = {k: metrics(y_test, v) for k, v in probs.items() if k != 'protocol'}
    log('history-matched test ' + json.dumps({k: round(v, 4) for k, v in sweep['history'].items()
                                               if isinstance(v, float)}))
    log('sweep accuracy ' + json.dumps({k: round(v['accuracy'], 4) for k, v in sweep.items()}))

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out_path.write_text(json.dumps({
        'protocol': args.protocol, 'model': args.model, 'input': args.input, 'seed': args.seed,
        'normalized': norm, 'checkpoint': args.checkpoint, 'n_params': n_params,
        'n_trainable': n_train, 'history': history, 'test': test, 'sweep': sweep,
        'test_files': [p.name for p, _ in splits['test']],
        'test_labels': y_test.tolist(),
        'test_probs': {k: np.round(v, 5).tolist() for k, v in probs.items()},
    }))
    log(f'saved {out_path}')


if __name__ == '__main__':
    main()
