"""CASIA2 metadata: compression history per file, source-image groups, grouped split.

Two problems of CASIA v2.0 are handled here.

1. **Compression confound.** The class label can be predicted from how each file
   was compressed, without looking at its content: all tampered ``.tif`` files
   are uncompressed, authentic files are JPEG, and the JPEG quality also differs
   by class (authentic mostly q84/q90, tampered mostly q93/q99).
   :func:`compression_table` records format and estimated JPEG quality.

2. **Source leakage.** A tampered image is built from one (copy-move, ``Tp_S``)
   or two (splicing, ``Tp_D``) authentic images, named in the file name, e.g.
   ``Tp_D_CND_M_N_ani00018_sec00096_00138.tif`` uses ``Au_ani_00018`` and
   ``Au_sec_00096``. :func:`source_groups` joins every tampered image with its
   sources (connected components), and :func:`grouped_train_val_test_split`
   keeps each component inside one split.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
META_CACHE = ROOT / 'data' / 'cache' / 'casia2_compression.json'

# libjpeg's standard luminance quantization table (quality 50), zig-zag-free (row order).
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)


def _luma_table(quality: int) -> np.ndarray:
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip(np.floor((_STD_LUMA * scale + 50) / 100), 1, 255)


_REF_TABLES = {q: np.sort(_luma_table(q)) for q in range(1, 101)}


def estimate_jpeg_quality(quant_table: Sequence[int]) -> tuple[int, float]:
    """Closest libjpeg quality for a luminance table, and the mean absolute error of the fit.

    Tables are compared sorted, so the coefficient order (zig-zag or row) does not matter.
    """
    table = np.sort(np.asarray(quant_table, dtype=np.float64))
    best_q, best_err = 0, float('inf')
    for q, ref in _REF_TABLES.items():
        err = float(np.abs(ref - table).mean())
        if err < best_err:
            best_q, best_err = q, err
    return best_q, best_err


def compression_info(path: str | Path) -> dict:
    """``{'format': 'jpeg'|'tiff'|'bmp'|..., 'compression': str, 'quality': int|None, 'q_fit_err': float|None, 'size': [w, h]}``."""
    with Image.open(path) as im:
        info = {'format': (im.format or '').lower(), 'size': list(im.size),
                'quality': None, 'q_fit_err': None}
        if im.format == 'JPEG':
            info['compression'] = 'jpeg'
            q, err = estimate_jpeg_quality(im.quantization[0])
            info['quality'], info['q_fit_err'] = q, round(err, 3)
        else:
            info['compression'] = str(im.info.get('compression', 'raw'))
    return info


def compression_table(samples: Sequence[tuple[Path, int]], cache: Path | None = META_CACHE) -> list[dict]:
    """:func:`compression_info` for every sample, cached on disk by file name."""
    stored: dict[str, dict] = {}
    if cache is not None and cache.exists():
        stored = json.loads(cache.read_text())
    missing = [p for p, _ in samples if p.name not in stored]
    for p in missing:
        stored[p.name] = compression_info(p)
    if missing and cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(stored))
    return [stored[p.name] for p, _ in samples]


def compression_key(info: dict) -> str:
    """Short label such as ``jpeg-q84`` or ``tiff-raw``."""
    if info['compression'] == 'jpeg':
        return f"jpeg-q{info['quality']}"
    return f"{info['format']}-{info['compression']}"


# ---------------------------------------------------------------- source groups

_AU_RE = re.compile(r'^Au_([a-z]+)_(\d+)$', re.IGNORECASE)
_SRC_RE = re.compile(r'^([a-z]+)(\d+)$', re.IGNORECASE)


def source_ids(path: Path) -> list[str]:
    """Normalized authentic-image ids an image is made of: ``['ani_00018', 'sec_00096']``.

    Authentic images return their own id; tampered images return their sources.
    """
    stem = path.stem
    m = _AU_RE.match(stem)
    if m:
        return [f'{m.group(1).lower()}_{m.group(2)}']
    parts = stem.split('_')
    if parts[0].lower() == 'tp' and len(parts) >= 8:
        ids = []
        for token in parts[5:7]:
            t = _SRC_RE.match(token)
            if t:
                ids.append(f"{t.group(1).lower()}_{int(t.group(2)):05d}")
        return ids
    return []


def source_groups(samples: Sequence[tuple[Path, int]]) -> np.ndarray:
    """Connected-component id per sample, joining images that share a source id."""
    parent = list(range(len(samples)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_owner: dict[str, int] = {}
    for i, (path, _label) in enumerate(samples):
        for sid in source_ids(path):
            j = first_owner.setdefault(sid, i)
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    roots = [find(i) for i in range(len(samples))]
    relabel = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([relabel[r] for r in roots])


def source_communities(samples: Sequence[tuple[Path, int]], seed: int = 42,
                       resolution: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Louvain communities of the source graph, used to cut its giant component.

    Nodes are authentic-image ids; every tampered image is an edge between its
    two sources (a self-loop for copy-move). Plain connected components put
    30% of CASIA2 into one component, because a few authentic images are reused
    as sources dozens of times. Louvain splits that component into communities.

    Returns ``(community, bridge)`` per sample: ``bridge`` is True for a
    tampered image whose two sources fall in different communities.
    """
    import networkx as nx

    graph = nx.Graph()
    ends = []
    for path, _label in samples:
        ids = source_ids(path)
        ids = ids if len(ids) == 2 else ids * 2
        graph.add_edge(ids[0], ids[1])
        ends.append(ids)
    communities = nx.community.louvain_communities(graph, resolution=resolution, seed=seed)
    member = {node: k for k, nodes in enumerate(sorted(communities, key=lambda c: min(c)))
              for node in nodes}
    community = np.array([member[a] for a, _b in ends])
    bridge = np.array([member[a] != member[b] for a, b in ends])
    return community, bridge


def grouped_train_val_test_split(
    samples: Sequence[tuple[Path, int]],
    seed: int = 42,
    n_folds: int = 10,
    resolution: float = 2.0,
    return_dropped: bool = False,
):
    """80/10/10 split, stratified by label, with no source image shared between splits.

    1. Group samples by Louvain community of the source graph
       (:func:`source_communities`).
    2. ``StratifiedGroupKFold`` with 10 folds over the non-bridge samples.
       The few communities built around heavily reused source images are
       tampered-rich and make one fold unbalanced, so the fold whose tampered
       share is closest to the dataset's becomes test, the next closest
       validation, and the rest training. The choice looks at labels only.
    3. A bridge (tampered image whose sources are in two communities) joins a
       split only if both communities are in that split; otherwise it is
       dropped, because it would share a source with another split.

    Returns ``(train_idx, val_idx, test_idx)``, plus ``dropped_idx`` when
    ``return_dropped``.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    labels = np.array([label for _p, label in samples])
    community, bridge = source_communities(samples, seed=seed, resolution=resolution)
    core = np.flatnonzero(~bridge)
    folds = [fold for _tr, fold in
             StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
             .split(np.zeros(len(core)), labels[core], community[core])]
    gap = [abs(labels[core[f]].mean() - labels.mean()) for f in folds]
    order = np.argsort(gap, kind='stable')
    role = {int(order[0]): 2, int(order[1]): 1}  # 0 train, 1 val, 2 test
    split_of_community: dict[int, int] = {}
    for k, fold_idx in enumerate(folds):
        for c in community[core[fold_idx]]:
            split_of_community[int(c)] = role.get(k, 0)

    ends = []
    for path, _label in samples:
        ids = source_ids(path)
        ends.append(ids if len(ids) == 2 else ids * 2)
    # community of each source id, from the core samples that contain it
    node_comm: dict[str, int] = {}
    for i in core:
        node_comm[ends[i][0]] = int(community[i])
        node_comm[ends[i][1]] = int(community[i])
    assignment = np.full(len(samples), -1)
    for i in core:
        assignment[i] = split_of_community[int(community[i])]
    for i in np.flatnonzero(bridge):
        a, b = ends[i]
        # a source that occurs only in bridges forms its own community, which
        # has no core sample; such a community is placed in training.
        sa = split_of_community.get(node_comm.get(a, -1), 0)
        sb = split_of_community.get(node_comm.get(b, -1), 0)
        if sa == sb:
            assignment[i] = sa
    train_idx = np.flatnonzero(assignment == 0)
    val_idx = np.flatnonzero(assignment == 1)
    test_idx = np.flatnonzero(assignment == 2)
    if return_dropped:
        return train_idx, val_idx, test_idx, np.flatnonzero(assignment == -1)
    return train_idx, val_idx, test_idx


def leakage_report(samples: Sequence[tuple[Path, int]], train_idx, test_idx) -> dict:
    """How many test images share a source image with some training image."""
    train_ids = {sid for i in train_idx for sid in source_ids(samples[i][0])}
    shared = [i for i in test_idx if set(source_ids(samples[i][0])) & train_ids]
    labels = np.array([l for _p, l in samples])
    return {
        'test_sharing_a_source_with_train': len(shared),
        'share': round(len(shared) / max(len(test_idx), 1), 4),
        'tampered_share': round(float(np.mean([i in set(shared) for i in test_idx if labels[i] == 1])), 4),
        'authentic_share': round(float(np.mean([i in set(shared) for i in test_idx if labels[i] == 0])), 4),
    }


def group_summary(samples: Sequence[tuple[Path, int]]) -> dict:
    groups = source_groups(samples)
    sizes = Counter(groups.tolist())
    n_unmatched = sum(1 for p, l in samples if l == 1 and not source_ids(p))
    return {
        'n_groups': len(sizes),
        'largest_groups': sorted(sizes.values(), reverse=True)[:10],
        'share_in_largest_group': max(sizes.values()) / len(samples),
        'tampered_without_parsed_sources': n_unmatched,
    }
