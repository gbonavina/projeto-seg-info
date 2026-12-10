"""Cross-dataset test: CASIA2-trained checkpoints on another dataset, without retraining.

Default target: the Columbia Uncompressed Image Splicing Detection dataset
(Hsu & Chang, ICME 2006): 183 authentic + 180 spliced images, all stored as
uncompressed TIFF in both classes. There, the CASIA2 compression shortcut
("uncompressed -> tampered") predicts *every* image as tampered, so a model
that learned the shortcut should lose its specificity, while a model that
learned tampering traces should not.

Each model sees the target images through its own protocol: as stored
(random_raw / grouped_raw) or re-encoded at a label-independent hashed quality
(norm / hist protocols). History matching is not applied to the target set.
Only the networks are evaluated (Random Forest models are not stored).

Usage:
  python scripts/cross_dataset_eval.py --auth-dir data/columbia/4cam_auth --tamp-dir data/columbia/4cam_splc
Writes results/cross_dataset/<name>.json and prints a table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from run_protocol import build_model, metrics, predict_proba  # noqa: E402
from src.pipeline import IMAGE_SIZE, hashed_quality, protocol_parts, render  # noqa: E402

EXTS = {'.tif', '.tiff', '.bmp', '.png', '.jpg', '.jpeg'}
PROTOCOLS = ['random_raw', 'grouped_raw', 'random_norm', 'grouped_norm', 'grouped_hist']


def list_images(folder: Path) -> list[Path]:
    """Images directly in ``folder`` (sub-folders such as edge masks are ignored)."""
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)


class Views(Dataset):
    def __init__(self, paths, use_ela, qualities):
        self.paths, self.use_ela, self.qualities = paths, use_ela, qualities

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = render(self.paths[i], self.use_ela, self.qualities[i]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return torch.from_numpy(np.array(im, dtype=np.uint8)).permute(2, 0, 1)


def views(paths, use_ela, norm, workers):
    qualities = [hashed_quality(p) if norm else None for p in paths]
    return torch.cat(list(DataLoader(Views(paths, use_ela, qualities), batch_size=32, num_workers=workers)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--auth-dir', type=Path, required=True)
    ap.add_argument('--tamp-dir', type=Path, required=True)
    ap.add_argument('--name', default='columbia')
    ap.add_argument('--protocols', nargs='+', default=PROTOCOLS)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--view', choices=('protocol', 'stored', 'norm'), default='protocol',
                    help="test-time preprocessing: the model's protocol (default), files as stored, "
                         'or re-encoded at the hashed quality, whatever the training protocol')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    auth, tamp = list_images(args.auth_dir), list_images(args.tamp_dir)
    paths = auth + tamp
    y = np.array([0] * len(auth) + [1] * len(tamp))
    formats = {}
    for p in paths:
        with Image.open(p) as im:
            formats[(im.format, int(p in tamp))] = formats.get((im.format, int(p in tamp)), 0) + 1
    print(f'{args.name}: {len(auth)} authentic, {len(tamp)} tampered; formats {formats}', flush=True)

    out_path = ROOT / 'results' / 'cross_dataset' / f'{args.name}.json'
    previous = json.loads(out_path.read_text())['runs'] if out_path.exists() else {}
    out = {'name': args.name, 'n_authentic': len(auth), 'n_tampered': len(tamp),
           'formats': {f'{k[0]}|{"tampered" if k[1] else "authentic"}': v for k, v in formats.items()},
           'files': [p.name for p in paths], 'labels': y.tolist(), 'runs': previous}  # merged with earlier runs
    cache = {}
    for protocol in args.protocols:
        _split, norm = protocol_parts(protocol)
        norm = {'protocol': norm, 'stored': False, 'norm': True}[args.view]
        for ckpt in sorted((ROOT / 'models' / 'protocols' / protocol).glob('*.pth')):
            model_name, inp = ckpt.stem.rsplit('_s', 1)[0].rsplit('_', 1)
            key = (inp, norm)
            if key not in cache:
                cache[key] = views(paths, inp == 'ela', norm, args.workers)
            model = build_model(model_name, pretrained=False)
            model.load_state_dict(torch.load(ckpt, map_location='cpu'))
            model.to(device)
            p = predict_proba(model, cache[key], device)
            out['runs'][f'{protocol}/{ckpt.stem}'] = {'metrics': metrics(y, p), 'probs': np.round(p, 5).tolist()}
            m = out['runs'][f'{protocol}/{ckpt.stem}']['metrics']
            print(f"{protocol:13} {ckpt.stem:22} acc {m['accuracy']:.3f} AUC {m['roc_auc']:.3f} "
                  f"recall {m['recall']:.3f} spec {m['specificity']:.3f}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out))
    print(f'saved {out_path}')


if __name__ == '__main__':
    main()
