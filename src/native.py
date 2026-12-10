"""Native-resolution views of CASIA2: no resizing, so pixel-level forensic traces survive.

77% of CASIA2 images are 384x256 (or 256x384). Every image is turned to
landscape with a transpose (a 90-degree turn moves pixels without resampling
them and keeps the 8x8 JPEG grid), then

* training: a random 256x384 crop (images of exactly that size are used whole;
  smaller sides are zero-padded), plus a random horizontal flip;
* evaluation: 256x384 tiles that cover the whole image, evenly spaced; the
  model's tampered probability is averaged over an image's tiles.

The compression protocol is the one of :mod:`src.pipeline`. Under ``norm`` a
training image is re-encoded at a quality drawn uniformly from ``Q_RANGE``
each time it is loaded (a fresh quality every epoch), and an evaluation image
at its hashed quality. ELA is computed on the whole image, before cropping.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.pipeline import Q_RANGE, hashed_quality, history_prequality, render

TILE_H, TILE_W = 256, 384


def _to_landscape(a: np.ndarray) -> np.ndarray:
    return a.transpose(1, 0, 2) if a.shape[0] > a.shape[1] else a


def _pad(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    if h >= TILE_H and w >= TILE_W:
        return a
    out = np.zeros((max(h, TILE_H), max(w, TILE_W), 3), dtype=a.dtype)
    out[:h, :w] = a
    return out


def _starts(length: int, tile: int) -> list[int]:
    n = math.ceil(length / tile)
    if n == 1:
        return [0]
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def tiles(a: np.ndarray) -> np.ndarray:
    a = _pad(_to_landscape(a))
    h, w = a.shape[:2]
    return np.stack([a[y:y + TILE_H, x:x + TILE_W] for y in _starts(h, TILE_H) for x in _starts(w, TILE_W)])


def _chw(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2) if a.ndim == 4 else \
        torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)


class NativeTrain(Dataset):
    """Random crops. With ``history``, authentic images get a tampered-like compression history,
    drawn anew at every load (src.pipeline.history_prequality with a random salt)."""

    def __init__(self, samples: Sequence[tuple[Path, int]], use_ela: bool, norm: bool, history: bool = False):
        self.samples, self.use_ela, self.norm, self.history = list(samples), use_ela, norm, history

    @property
    def labels(self):
        return [l for _p, l in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        q = int(torch.randint(Q_RANGE[0], Q_RANGE[1] + 1, ())) if self.norm else None
        pre = history_prequality(path, label, salt=f'{int(torch.randint(0, 2 ** 31, ()))}:') if self.history else None
        a = _pad(_to_landscape(np.array(render(path, self.use_ela, (pre, q)), dtype=np.uint8)))
        h, w = a.shape[:2]
        y = int(torch.randint(0, h - TILE_H + 1, ()))
        x = int(torch.randint(0, w - TILE_W + 1, ()))
        a = a[y:y + TILE_H, x:x + TILE_W]
        if torch.rand(()) < 0.5:
            a = a[:, ::-1]
        return _chw(a).float().div_(255), torch.tensor(label)


class NativeEval(Dataset):
    """Yields (tiles uint8 [k, 3, 256, 384], label, index). ``quality``: None, 'protocol', or an int."""

    def __init__(self, samples, use_ela: bool, norm: bool, quality='protocol', history: bool = False):
        self.samples, self.use_ela, self.norm, self.quality = list(samples), use_ela, norm, quality
        self.history = history

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        if self.quality == 'protocol':
            q = hashed_quality(path) if self.norm else None
        elif self.quality == 'stored':
            q = None
        else:
            q = int(self.quality)
        pre = history_prequality(path, label) if self.history else None
        a = np.array(render(path, self.use_ela, (pre, q)), dtype=np.uint8)
        return _chw(tiles(a)), label, i


def collate_tiles(batch):
    xs, ys, idx = zip(*batch)
    owner = torch.cat([torch.full((len(x),), k) for k, x in enumerate(xs)])
    return torch.cat(xs), torch.tensor(ys), owner
