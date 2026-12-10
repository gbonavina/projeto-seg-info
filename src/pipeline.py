"""Evaluation protocols for CASIA2 that control compression and source leakage.

A *protocol* fixes two things:

* **split**: ``random`` is the original stratified 80/10/10 split
  (:func:`src.preprocessing.stratified_train_val_test_split`); ``grouped``
  keeps every source image and all images made from it in one split
  (:func:`src.casia2_meta.grouped_train_val_test_split`).
* **recompression**: with ``norm``, every image of both classes is decoded and
  re-encoded as JPEG at a quality drawn independently of its label, before the
  RGB or ELA view is computed. This removes the label information carried by
  the stored format (uncompressed TIFF vs. JPEG) and by the stored JPEG
  quality (authentic mostly q84/q90, tampered mostly q93/q99). With ``raw``
  the image is used as stored, as in Experiments 01 and 02.

Training images under ``norm`` get a new quality every epoch: ``N_TRAIN_VARIANTS``
pre-rendered copies with qualities drawn uniformly from ``Q_RANGE``, used in
turn. Validation and test images get one quality each, fixed by a hash of the
file name, drawn from the same range.

All views are 224x224 uint8 tensors cached under ``data/cache/protocols``.
"""

from __future__ import annotations

import os
import zlib
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.casia2_meta import grouped_train_val_test_split
from src.preprocessing import collect_casia2_samples, stratified_train_val_test_split
from utils.ela import compute_ela, jpeg_roundtrip

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / 'data' / 'cache' / 'protocols'
IMAGE_SIZE = 224
Q_RANGE = (70, 95)          # inclusive range of normalization qualities
N_TRAIN_VARIANTS = 5        # re-encoded copies of the training set under ``norm``
SPLIT_SEED = 42

PROTOCOLS = {
    'random_raw': ('random', False),
    'grouped_raw': ('grouped', False),
    'random_norm': ('random', True),
    'grouped_norm': ('grouped', True),
    'grouped_hist': ('grouped', True),
}
# Protocols whose authentic images get the tampered images' compression history
# (see ``history_prequality``) before normalization.
HISTORY_PROTOCOLS = {'grouped_hist'}


def protocol_parts(protocol: str) -> tuple[str, bool]:
    if protocol not in PROTOCOLS:
        raise ValueError(f'unknown protocol {protocol!r}; choose from {sorted(PROTOCOLS)}')
    return PROTOCOLS[protocol]


def split_indices(samples: Sequence[tuple[Path, int]], split: str, seed: int = SPLIT_SEED):
    if split == 'random':
        return stratified_train_val_test_split([label for _p, label in samples], seed=seed)
    if split == 'grouped':
        return grouped_train_val_test_split(samples, seed=seed)
    raise ValueError(split)


def load_splits(protocol: str) -> dict[str, list[tuple[Path, int]]]:
    split, _norm = protocol_parts(protocol)
    samples = collect_casia2_samples()
    tr, va, te = split_indices(samples, split)
    return {'train': [samples[i] for i in tr], 'val': [samples[i] for i in va],
            'test': [samples[i] for i in te]}


def uses_history(protocol: str) -> bool:
    return protocol in HISTORY_PROTOCOLS


def _unit_hash(text: str) -> float:
    """Uniform [0, 1) from a cryptographic hash (CRC32 is linear: salted CRCs of one name correlate)."""
    import hashlib
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), 'big') / 2 ** 64


_TAMPERED_JPEG = None


def _tampered_jpeg_profile() -> tuple[float, list[tuple[int, float]]]:
    """Share of tampered images stored as JPEG, and the distribution of their qualities."""
    global _TAMPERED_JPEG
    if _TAMPERED_JPEG is None:
        from collections import Counter

        from src.casia2_meta import compression_table
        samples = collect_casia2_samples()
        tampered = [(p, l) for p, l in samples if l == 1]
        info = compression_table(tampered)
        quals = Counter(i['quality'] for i in info if i['compression'] == 'jpeg')
        n_jpeg = sum(quals.values())
        cum, acc = [], 0.0
        for q, n in sorted(quals.items()):
            acc += n / n_jpeg
            cum.append((q, acc))
        _TAMPERED_JPEG = (n_jpeg / len(tampered), cum)
    return _TAMPERED_JPEG


def history_prequality(path: Path, label: int, salt: str = '') -> int | None:
    """JPEG quality that gives an authentic image the compression history of a tampered one.

    CASIA2 tampered images are composites of authentic JPEGs, stored either
    as JPEG (40%, almost all at q93) or as uncompressed TIFF (60%). An
    authentic image is re-saved as JPEG with the same probability, at a quality
    drawn from the tampered JPEGs' quality distribution; otherwise it is kept
    as stored, which matches the TIFF path (decoded JPEG, saved losslessly).
    The draw uses a hash of the file name, so it is independent of content.
    Tampered images are left as they are (None).
    """
    if label == 1:
        return None
    share, cum = _tampered_jpeg_profile()
    if _unit_hash(f'{salt}hist:{path.name}') >= share:
        return None
    u = _unit_hash(f'{salt}histq:{path.name}')
    return next(q for q, c in cum if u < c or c == cum[-1][1])


def hashed_quality(path: Path, salt: str = '') -> int:
    """Label-independent quality for an evaluation image, fixed by its file name."""
    lo, hi = Q_RANGE
    return lo + zlib.crc32(f'{salt}{path.name}'.encode()) % (hi - lo + 1)


def render(path: Path, use_ela: bool, quality) -> Image.Image:
    """The RGB or ELA view of ``path``.

    ``quality`` is None (as stored), an int (re-encode as JPEG at it), or a
    pair ``(pre, q)``: re-encode at ``pre`` (history matching), then at ``q``;
    either element may be None.
    """
    with Image.open(path) as im:
        image = im.convert('RGB')
    steps = quality if isinstance(quality, (tuple, list)) else (quality,)
    for q in steps:
        if q is not None:
            image = jpeg_roundtrip(image, int(q))
    return compute_ela(image) if use_ela else image


class _RenderDataset(Dataset):
    def __init__(self, paths, use_ela, qualities):
        self.paths, self.use_ela, self.qualities = list(paths), use_ela, list(qualities)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = render(self.paths[i], self.use_ela, self.qualities[i])
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1)


def render_tensor(paths: Sequence[Path], use_ela: bool, qualities: Sequence[int | None],
                  cache_name: str, num_workers: int = 16) -> torch.Tensor:
    """uint8 [N, 3, 224, 224] views, rendered once and cached on disk.

    The resize matches ``transforms.Resize((224, 224))`` on a PIL image used by
    the original pipeline (bilinear with antialias).
    """
    path = CACHE_DIR / f'{cache_name}.pt'
    key = [(str(p), list(q) if isinstance(q, tuple) else q) for p, q in zip(paths, qualities)]
    if path.exists():
        data = torch.load(path)
        if data['key'] == key and data['use_ela'] == use_ela:
            return data['images']
    print(f'  rendering {cache_name} ({len(paths)} images)', flush=True)
    loader = DataLoader(_RenderDataset(paths, use_ela, qualities), batch_size=64,
                        num_workers=num_workers)
    images = torch.cat(list(loader))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save({'images': images, 'key': key, 'use_ela': use_ela}, tmp)
    tmp.replace(path)
    return images


def view_name(use_ela: bool) -> str:
    return 'ela' if use_ela else 'rgb'


def eval_qualities(samples, norm: bool, quality_override=None) -> list[int | None]:
    """Per-image quality for an evaluation set.

    ``quality_override``: ``None`` uses the protocol (hashed quality under
    ``norm``, stored file under ``raw``); ``'stored'`` uses the file as
    stored; an int re-encodes every image at that quality.
    """
    if quality_override == 'stored':
        return [None] * len(samples)
    if isinstance(quality_override, int):
        return [quality_override] * len(samples)
    return [hashed_quality(p) if norm else None for p, _ in samples]


def eval_tensor(protocol: str, split_name: str, samples, use_ela: bool,
                quality_override=None, num_workers: int = 16, history: bool | None = None) -> torch.Tensor:
    """Evaluation views. ``history`` (default: the protocol's) applies history matching first."""
    split, norm = protocol_parts(protocol)
    history = uses_history(protocol) if history is None else history
    qualities = eval_qualities(samples, norm, quality_override)
    if quality_override is None:
        tag = 'hashq' if norm else 'stored'
    else:
        tag = 'stored' if quality_override == 'stored' else f'q{quality_override}'
    name = f'{split}_{split_name}_{view_name(use_ela)}_{tag}'
    if history:
        qualities = [(history_prequality(p, l), q) for (p, l), q in zip(samples, qualities)]
        name = f'{split}_hist_{split_name}_{view_name(use_ela)}_{tag}'
    return render_tensor([p for p, _ in samples], use_ela, qualities, name, num_workers)


def train_variants(protocol: str, samples, use_ela: bool, num_workers: int = 16) -> list[torch.Tensor]:
    """Training views: one stored copy under ``raw``; ``N_TRAIN_VARIANTS`` re-encoded copies under ``norm``."""
    split, norm = protocol_parts(protocol)
    paths = [p for p, _ in samples]
    if not norm:
        return [render_tensor(paths, use_ela, [None] * len(paths),
                              f'{split}_train_{view_name(use_ela)}_stored', num_workers)]
    history = uses_history(protocol)
    variants = []
    for k in range(N_TRAIN_VARIANTS):
        qualities = [hashed_quality(p, salt=f'train{k}:') for p in paths]
        name = f'{split}_train_{view_name(use_ela)}_var{k}'
        if history:
            qualities = [(history_prequality(p, l, salt=f'train{k}:'), q)
                         for (p, l), q in zip(samples, qualities)]
            name = f'{split}_hist_train_{view_name(use_ela)}_var{k}'
        variants.append(render_tensor(paths, use_ela, qualities, name, num_workers))
    return variants


class TensorViews(Dataset):
    """Serves uint8 views as float [0, 1]; ``set_epoch`` picks the training variant."""

    def __init__(self, variants: list[torch.Tensor], labels: Sequence[int], train: bool):
        self.variants = variants
        self.labels_t = torch.as_tensor(list(labels), dtype=torch.long)
        self.train = train
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    @property
    def labels(self):
        return self.labels_t.tolist()

    def __len__(self):
        return len(self.labels_t)

    def __getitem__(self, i):
        x = self.variants[self.epoch % len(self.variants)][i].float().div_(255)
        if self.train and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return x, self.labels_t[i]
