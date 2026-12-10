"""Train the pre-trained ViT-B/16 on CASIA2 and evaluate on the full test split.

Usage:
    python scripts/train_vit.py                 # RGB
    python scripts/train_vit.py --ela           # ELA input
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from torch.utils.data import DataLoader, Dataset  # noqa: E402

from src.preprocessing import (CASIA2ImageDataset, StratifiedBatchSampler,  # noqa: E402
                               collect_casia2_samples, stratified_train_val_test_split)
from src.vit_model import ViTClassifier  # noqa: E402

CACHE_DIR = ROOT / 'data' / 'cache'


def build_cache(samples, use_ela, image_size, num_workers):
    """Decode + resize (+ ELA) every image once and keep it as uint8 [N, 3, H, W].

    Uses the project's CASIA2ImageDataset with train=False, so the pixels are
    exactly what get_dataloaders produces (minus the random flip, applied later).
    """
    ds = CASIA2ImageDataset(samples, image_size=image_size, train=False, use_ela=use_ela)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=num_workers)
    images = torch.empty((len(ds), 3, image_size, image_size), dtype=torch.uint8)
    labels = torch.empty(len(ds), dtype=torch.long)
    i = 0
    for x, y in loader:
        n = len(y)
        images[i:i + n] = (x * 255).round().to(torch.uint8)
        labels[i:i + n] = y
        i += n
        print(f'  cached {i}/{len(ds)}', end='\r', flush=True)
    print()
    return images, labels


def load_or_build_cache(split, samples, use_ela, image_size, seed, num_workers):
    mode = 'ela' if use_ela else 'rgb'
    path = CACHE_DIR / f'casia2_{split}_{mode}_{image_size}_seed{seed}.pt'
    if path.exists():
        data = torch.load(path)
        if data['paths'] == [str(p) for p, _ in samples]:
            print(f'loaded cache {path.name}', flush=True)
            return data['images'], data['labels']
    print(f'building cache {path.name} ({len(samples)} images)', flush=True)
    images, labels = build_cache(samples, use_ela, image_size, num_workers)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({'images': images, 'labels': labels, 'paths': [str(p) for p, _ in samples]}, path)
    return images, labels


class CachedDataset(Dataset):
    def __init__(self, images, labels, train):
        self.images = images
        self.labels_t = labels
        self.train = train

    def __len__(self):
        return len(self.labels_t)

    @property
    def labels(self):
        return self.labels_t.tolist()

    def __getitem__(self, idx):
        x = self.images[idx].float().div_(255)
        if self.train and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return x, self.labels_t[idx]


def get_cached_dataloaders(batch_size, image_size, seed, use_ela, num_workers):
    """Same 80/10/10 split and stratified batches as get_dataloaders, served from RAM."""
    samples = collect_casia2_samples()
    train_idx, val_idx, test_idx = stratified_train_val_test_split(
        [label for _p, label in samples], seed=seed)
    loaders = {}
    for split, idx in (('train', train_idx), ('val', val_idx), ('test', test_idx)):
        split_samples = [samples[i] for i in idx]
        images, labels = load_or_build_cache(split, split_samples, use_ela, image_size,
                                             seed, num_workers)
        ds = CachedDataset(images, labels, train=(split == 'train'))
        sampler = StratifiedBatchSampler(ds.labels, batch_size=batch_size,
                                         shuffle=(split == 'train'), seed=seed)
        loaders[split] = DataLoader(ds, batch_sampler=sampler, num_workers=0,
                                    pin_memory=torch.cuda.is_available())
    return loaders


def test_metrics(model, loader, device):
    model.to(device).eval()
    probs, labels = [], []
    with torch.no_grad():
        for images, y in loader:
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                logits = model(images.to(device, non_blocking=True))
            probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
            labels.append(y)
    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()
    preds = (probs >= 0.5).astype(int)
    return {
        'accuracy': accuracy_score(labels, preds),
        'precision': precision_score(labels, preds, zero_division=0),
        'recall': recall_score(labels, preds, zero_division=0),
        'f1': f1_score(labels, preds, zero_division=0),
        'roc_auc': roc_auc_score(labels, probs),
        'confusion_matrix': confusion_matrix(labels, preds).tolist(),
        'n_test': int(len(labels)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ela', action='store_true')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--trainable-blocks', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--backbone-lr', type=float, default=1e-5)
    parser.add_argument('--num-workers', type=int, default=16, help='workers for the one-time cache build')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default=None)
    parser.add_argument('--cpu-threads', type=int, default=2,
                        help='torch intra-op threads; the default (one per core) thrashes on a busy server')
    args = parser.parse_args()

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    tag = 'vit_ela' if args.ela else 'vit_rgb'

    loaders = get_cached_dataloaders(batch_size=args.batch_size, image_size=224, seed=args.seed,
                                     use_ela=args.ela, num_workers=args.num_workers)
    model = ViTClassifier(n_classes=2, trainable_blocks=args.trainable_blocks)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[{tag}] params: {n_total:,} total, {n_train:,} trainable', flush=True)

    ckpt = ROOT / 'models' / f'best_{tag}_model.pth'
    history, best = model.fit(loaders['train'], loaders['val'], epochs=args.epochs, lr=args.lr,
                              backbone_lr=args.backbone_lr, device=device, save_path=str(ckpt))

    model.load_state_dict(best)
    metrics = test_metrics(model, loaders['test'], device)
    print(f'[{tag}] test: ' + json.dumps({k: v for k, v in metrics.items()}), flush=True)

    out = ROOT / 'results' / f'{tag}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({'args': vars(args), 'n_params': n_total, 'n_trainable': n_train,
                               'history': history, 'test': metrics}, indent=2))
    print(f'[{tag}] saved {out} and {ckpt}', flush=True)


if __name__ == '__main__':
    main()
