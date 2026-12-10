"""ViT attention maps on tampered CASIA2 test images vs. the ground-truth tamper mask.

Two explanation methods, both computed from the 12 self-attention layers:

* rollout      - Attention rollout (Abnar & Zuidema, 2020). Class-agnostic:
                 where the [CLS] token gathers information from.
* grad_attn    - Gradient-weighted attention relevance (Chefer, Gur & Wolf, 2021,
                 "Generic Attention-model Explainability..."). Class-specific:
                 R <- R + mean_h(relu(dA * A)) @ R, with gradients of the
                 *tampered* logit. This is the main map.

Outputs (experiments/figures/ and results/):
  vit_attention_examples.png   correctly detected tampered images (ELA model)
  vit_attention_failures.png   tampered images the ELA model missed
  vit_attention_rollout.png    same examples as the first figure, rollout maps
  results/attention_localization.json   per-image ROC-AUC of each map vs. GT mask

Usage: python scripts/attention_maps.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from src.preprocessing import collect_casia2_samples, stratified_train_val_test_split  # noqa: E402
from src.vit_model import ViTClassifier  # noqa: E402
from utils.ela import compute_ela  # noqa: E402

GT_DIR = ROOT / 'data' / 'CASIA2' / 'CASIA 2 Groundtruth'
FIG_DIR = ROOT / 'experiments' / 'figures'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
GRID = 14  # 224 / 16 patches per side


# --------------------------------------------------------------------------- attention capture

class AttentionRecorder:
    """Make every torchvision EncoderBlock return its attention weights and keep their gradients."""

    def __init__(self, model):
        self.attn = []
        for block in model.backbone.encoder.layers:
            mha = block.self_attention
            mha.forward = self._explicit(mha)

    def _explicit(self, mha):
        """Re-implementation of nn.MultiheadAttention (eval mode, self-attention) that keeps
        the softmax matrix on the autograd path, so its gradient can be read."""
        def forward(q, k, v, **_kwargs):
            b, t, c = q.shape
            h = mha.num_heads
            qkv = F.linear(q, mha.in_proj_weight, mha.in_proj_bias)
            qkv = qkv.reshape(b, t, 3, h, c // h).permute(2, 0, 3, 1, 4)  # [3, B, H, T, d]
            q_, k_, v_ = qkv[0], qkv[1], qkv[2]
            attn = torch.softmax((q_ @ k_.transpose(-2, -1)) / (c // h) ** 0.5, dim=-1)
            if attn.requires_grad:
                attn.retain_grad()
            self.attn.append(attn)                                  # [B, H, T, T]
            out = (attn @ v_).transpose(1, 2).reshape(b, t, c)
            return mha.out_proj(out), None
        return forward

    def clear(self):
        self.attn = []


def explain(model, recorder, x, target=1):
    """Return (prob_tampered, rollout_map, grad_attn_map), maps as [GRID, GRID] numpy arrays."""
    recorder.clear()
    model.zero_grad(set_to_none=True)
    x = x.to(DEVICE).requires_grad_(True)  # so attention in frozen blocks also gets gradients
    logits = model(x)
    logits[0, target].backward()
    prob = torch.softmax(logits.detach().float(), dim=1)[0, 1].item()

    tokens = recorder.attn[0].shape[-1]
    eye = torch.eye(tokens, device=DEVICE)
    rollout = eye.clone()
    relevance = eye.clone()
    for a in recorder.attn:
        a_ = a.detach()[0].float()                    # [heads, T, T]
        g_ = a.grad[0].float()
        # rollout: head mean + residual, row-normalised
        r = a_.mean(0) + eye
        rollout = (r / r.sum(-1, keepdim=True)) @ rollout
        # gradient-weighted relevance
        relevance = relevance + (g_ * a_).clamp(min=0).mean(0) @ relevance

    def cls_map(m):
        v = m[0, 1:].reshape(GRID, GRID).cpu().numpy()
        v = v - v.min()
        return v / v.max() if v.max() > 0 else v

    return prob, cls_map(rollout), cls_map(relevance)


# --------------------------------------------------------------------------- data helpers

def gt_mask(path):
    f = GT_DIR / f'{path.stem}_gt.png'
    if not f.exists():
        return None
    return np.array(Image.open(f).convert('L')) > 127


def upsample(m, size_hw):
    t = torch.from_numpy(m)[None, None].float()
    return F.interpolate(t, size=size_hw, mode='bilinear', align_corners=False)[0, 0].numpy()


def center_prior(size_hw):
    h, w = size_hw
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-(((yy - h / 2) / (h / 3)) ** 2 + ((xx - w / 2) / (w / 3)) ** 2))


def pixel_auc(score, mask):
    return float(roc_auc_score(mask.ravel(), score.ravel()))


# --------------------------------------------------------------------------- plotting

def overlay(ax, img, m, mask=None, color=(0.80, 0.10, 0.10)):
    """Grayscale image + single-hue heat overlay (alpha = relevance) + GT contour."""
    gray = np.asarray(img.convert('L'), dtype=float) / 255
    ax.imshow(gray, cmap='gray', vmin=0, vmax=1)
    rgba = np.zeros((*m.shape, 4))
    rgba[..., :3] = color
    rgba[..., 3] = np.clip(m, 0, 1) * 0.85
    ax.imshow(rgba)
    if mask is not None:
        ax.contour(mask, levels=[0.5], colors=['#00c8ff'], linewidths=1.2)


def figure(rows, method, path, title):
    cols = ['Tampered image', 'Ground-truth mask', 'ELA input',
            f'ViT-RGB  ({method})', f'ViT-ELA  ({method})']
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.0 * len(cols), 2.25 * len(rows) + 0.6))
    axes = np.atleast_2d(axes)
    for i, r in enumerate(rows):
        hw = r['mask'].shape
        axes[i, 0].imshow(r['img'])
        axes[i, 1].imshow(r['mask'], cmap='gray', vmin=0, vmax=1)
        axes[i, 2].imshow(r['ela_img'])
        for j, tag in ((3, 'rgb'), (4, 'ela')):
            m = upsample(r[tag][method], hw)
            overlay(axes[i, j], r['img'], m, r['mask'])
            auc = r[tag][f'{method}_auc']
            axes[i, j].set_xlabel(f"p(tampered)={r[tag]['prob']:.2f}   AUC={auc:.2f}", fontsize=8)
        axes[i, 0].set_ylabel(f"{r['name'][:28]}\n({r['fmt']}, mask {r['cover']:.0%})", fontsize=7)
    for j, c in enumerate(cols):
        axes[0, j].set_title(c, fontsize=10)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.text(0.5, 0.005, 'Red = relevance (normalised per image). Cyan contour = ground-truth tampered region. '
             'AUC = pixel-level ROC-AUC of the map vs. the mask (0.5 = chance).',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main():
    samples = collect_casia2_samples()
    _, _, test_idx = stratified_train_val_test_split([l for _, l in samples], seed=42)
    test = [samples[i] for i in test_idx]
    tampered = [(i, p) for i, (p, l) in enumerate(test) if l == 1]

    caches = {t: torch.load(f'data/cache/casia2_test_{t}_224_seed42.pt') for t in ('rgb', 'ela')}
    for c in caches.values():
        assert c['paths'] == [str(p) for p, _ in test], 'cache does not match test split'

    models, recorders = {}, {}
    for t in ('rgb', 'ela'):
        m = ViTClassifier(pretrained=False)
        m.load_state_dict(torch.load(f'models/best_vit_{t}_model.pth', map_location='cpu'))
        m.to(DEVICE).eval()
        models[t], recorders[t] = m, AttentionRecorder(m)

    records_cache = ROOT / 'data' / 'cache' / 'attention_records.pt'
    records = torch.load(records_cache, weights_only=False) if records_cache.exists() else None
    if records is not None:
        print(f'loaded {len(records)} cached attention records ({records_cache.name})', flush=True)
    for k, (i, path) in enumerate([] if records is not None else tampered):
        if k == 0:
            records = []
        mask = gt_mask(path)
        if mask is None or not mask.any() or mask.all():
            continue
        rec = {'name': path.stem, 'fmt': path.suffix.lower()[1:], 'cover': float(mask.mean()), 'idx': i}
        for t in ('rgb', 'ela'):
            x = caches[t]['images'][i:i + 1].float() / 255
            prob, ro, ga = explain(models[t], recorders[t], x)
            rec[t] = {'prob': prob, 'rollout': ro, 'grad_attn': ga,
                      'rollout_auc': pixel_auc(upsample(ro, mask.shape), mask),
                      'grad_attn_auc': pixel_auc(upsample(ga, mask.shape), mask)}
        rec['center_auc'] = pixel_auc(center_prior(mask.shape), mask)
        records.append(rec)
        if (k + 1) % 25 == 0 or k + 1 == len(tampered):
            print(f'  attention maps: {k + 1}/{len(tampered)} tampered test images', flush=True)
    if not records_cache.exists():
        torch.save(records, records_cache)

    # ---------------- localisation summary
    def summarise(rs):
        out = {'n': len(rs), 'center_prior_auc_mean': float(np.mean([r['center_auc'] for r in rs]))}
        for t in ('rgb', 'ela'):
            for meth in ('rollout', 'grad_attn'):
                v = np.array([r[t][f'{meth}_auc'] for r in rs])
                out[f'vit_{t}_{meth}_auc_mean'] = float(v.mean())
                out[f'vit_{t}_{meth}_auc_median'] = float(np.median(v))
                out[f'vit_{t}_{meth}_frac_above_0.5'] = float((v > 0.5).mean())
        return out

    detected_ela = [r for r in records if r['ela']['prob'] >= 0.5]
    summary = {
        'all_tampered_with_mask': summarise(records),
        'detected_by_vit_ela': summarise(detected_ela),
        'by_format': {f: summarise([r for r in records if r['fmt'] == f]) for f in ('jpg', 'tif')},
        'notes': 'pixel-level ROC-AUC between the upsampled 14x14 map and the GT mask at native '
                 'resolution, per image, then averaged. center_prior = fixed Gaussian centred on the image.',
    }
    Path('results').mkdir(exist_ok=True)
    Path('results/attention_localization.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary['all_tampered_with_mask'], indent=1))

    # ---------------- figure selection (deterministic)
    def load_row(r):
        p = test[r['idx']][0]
        r = dict(r)
        r['img'] = Image.open(p).convert('RGB')
        r['ela_img'] = compute_ela(p)
        r['mask'] = gt_mask(p)
        if r['mask'].shape != r['img'].size[::-1]:  # rare size mismatch in CASIA2
            r['mask'] = np.array(Image.fromarray(r['mask']).resize(r['img'].size, Image.NEAREST))
        return r

    pool = sorted((r for r in detected_ela if 0.03 <= r['cover'] <= 0.4), key=lambda r: r['name'])
    jpg = [r for r in pool if r['fmt'] == 'jpg']
    tif = [r for r in pool if r['fmt'] == 'tif']
    # spread picks across the sorted list so they are not cherry-picked by score
    pick = lambda lst, n: [lst[int(j * len(lst) / n)] for j in range(n)] if len(lst) >= n else lst
    examples = pick(jpg, 3) + pick(tif, 3)
    missed = sorted((r for r in records if r['ela']['prob'] < 0.5 and 0.03 <= r['cover'] <= 0.4),
                    key=lambda r: r['name'])
    failures = pick(missed, 3)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ex_rows = [load_row(r) for r in examples]
    figure(ex_rows, 'grad_attn', FIG_DIR / 'vit_attention_examples.png',
           'ViT attention relevance on tampered test images correctly detected by ViT-ELA')
    figure(ex_rows, 'rollout', FIG_DIR / 'vit_attention_rollout.png',
           'Attention rollout (class-agnostic) on the same images')
    if failures:
        figure([load_row(r) for r in failures], 'grad_attn', FIG_DIR / 'vit_attention_failures.png',
               'Tampered test images missed by ViT-ELA (p(tampered) < 0.5)')

    sel = {'examples': [r['name'] for r in examples], 'failures': [r['name'] for r in failures]}
    Path('results/attention_figure_images.json').write_text(json.dumps(sel, indent=2))
    print('figures ->', FIG_DIR)


if __name__ == '__main__':
    main()
