"""Grad-CAM localization of protocol checkpoints against the CASIA2 tampering masks.

For every requested run (protocol/model_input, all available seeds), Grad-CAM
for the *tampered* class is computed on the tampered test images of that
protocol's test set whose mask has the image's size, using the protocol's own
test view (224x224). Maps are upsampled (bilinear) to 224x224 and min-max
normalized; masks are resized nearest-neighbour and binarized at 127.

Per-image metrics, as in Experiment 02 §5:
  pixel-AUC   how well the map ranks tampered pixels above the others (0.5 = chance)
  pointing    the map's maximum falls inside the mask
  lift        share of map mass inside the mask / mask's share of the image (1 = chance)
  IoU@0.5     IoU of the map thresholded at 0.5 and the mask
Baselines: a uniform map, and a centred Gaussian (sigma = 1/4 of the side).

Writes results/gradcam_localization.json and, with --figure, a figure of
examples: tampered images in both the random and the grouped test set,
detected by both figure models, with a mask covering 3-40% of the image,
sorted by file name and sampled at even intervals (not chosen by score).

Usage:
  python scripts/gradcam_eval.py --runs random_raw/resnet18_pt_ela grouped_norm/resnet18_pt_rgb \
      grouped_norm/resnet18_pt_ela --figure random_raw/resnet18_pt_ela grouped_norm/resnet18_pt_rgb
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from protocol_report import fast_auc  # noqa: E402
from run_protocol import build_model  # noqa: E402
from src.pipeline import eval_tensor, load_splits  # noqa: E402

MASK_DIR = ROOT / 'data' / 'CASIA2' / 'CASIA 2 Groundtruth'
OUT = ROOT / 'results' / 'gradcam_localization.json'
FIG = ROOT / 'experiments' / 'figures' / 'gradcam_shortcut_vs_controlled.png'
SIZE = 224


def target_layer(model, name):
    if name in ('resnet18',):
        return model.layer4
    if name == 'resnet18_pt':
        return model.net.layer4
    if name == 'cnn':
        return model.conv_layers[-1]
    raise ValueError(f'Grad-CAM not set up for {name}')


def gradcam(model, layer, x, device):
    """Tampered-class Grad-CAM maps [N, 224, 224] in [0, 1] and tampered probabilities."""
    acts, grads = {}, {}

    def keep(_m, _i, o):
        acts['a'] = o
        o.register_hook(lambda g: grads.__setitem__('g', g))

    h1 = layer.register_forward_hook(keep)
    model.eval()
    maps, probs = [], []
    for i in range(0, len(x), 32):
        xb = x[i:i + 32].to(device).float().div_(255).requires_grad_(True)
        logits = model(xb)
        model.zero_grad(set_to_none=True)
        logits[:, 1].sum().backward()
        a, g = acts['a'].detach(), grads['g'].detach()
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(SIZE, SIZE), mode='bilinear', align_corners=False)[:, 0]
        lo = cam.amin(dim=(1, 2), keepdim=True)
        hi = cam.amax(dim=(1, 2), keepdim=True)
        maps.append(((cam - lo) / (hi - lo).clamp_min(1e-8)).cpu())
        probs.append(torch.softmax(logits.detach().float(), 1)[:, 1].cpu())
    h1.remove()
    return torch.cat(maps).numpy(), torch.cat(probs).numpy()


def load_mask(path: Path):
    mp = MASK_DIR / f'{path.stem}_gt.png'
    if not mp.exists():
        return None
    with Image.open(path) as im, Image.open(mp) as m:
        if im.size != m.size:
            return None
        m = m.convert('L').resize((SIZE, SIZE), Image.NEAREST)
    mask = np.asarray(m) > 127
    return mask if 0 < mask.mean() < 1 else None


def scores(cam, mask):
    y = mask.ravel().astype(int)
    c = cam.ravel()
    area = mask.mean()
    inside = c[y == 1].sum() / max(c.sum(), 1e-8)
    binar = cam >= 0.5
    union = (binar | mask).sum()
    return {'pixel_auc': float(fast_auc(y, c)),
            'pointing': float(mask.ravel()[int(np.argmax(c))]),
            'lift': float(inside / area),
            'iou': float((binar & mask).sum() / union) if union else 0.0,
            'mask_area': float(area)}


def summarize(rows):
    keys = ('pixel_auc', 'pointing', 'lift', 'iou')
    out = {'n': len(rows)}
    for k in keys:
        v = np.array([r[k] for r in rows])
        out[k] = {'mean': round(float(v.mean()), 4), 'median': round(float(np.median(v)), 4)}
    return out


def centred_gaussian():
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    s = SIZE / 4
    g = np.exp(-((yy - SIZE / 2) ** 2 + (xx - SIZE / 2) ** 2) / (2 * s * s))
    return g / g.max()


def run_maps(protocol, model_name, inp, seed, samples, idx, device):
    ckpt = ROOT / 'models' / 'protocols' / protocol / f'{model_name}_{inp}_s{seed}.pth'
    if not ckpt.exists():
        return None
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    model.to(device)
    x = eval_tensor(protocol, 'test', samples, inp == 'ela')[idx]
    return gradcam(model, target_layer(model, model_name), x, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='protocol/model_input, e.g. grouped_norm/resnet18_pt_rgb')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--figure', nargs='*', default=None, help='two or three runs to draw (seed 0)')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    gauss = centred_gaussian()
    cache = {}
    for run in args.runs:
        protocol, mi = run.split('/')
        model_name, inp = mi.rsplit('_', 1)
        test = load_splits(protocol)['test']
        idx, masks = [], []
        for i, (p, l) in enumerate(test):
            if l == 1:
                m = load_mask(p)
                if m is not None:
                    idx.append(i)
                    masks.append(m)
        per_seed = {}
        for seed in args.seeds:
            got = run_maps(protocol, model_name, inp, seed, test, idx, device)
            if got is None:
                continue
            maps, probs = got
            rows = [scores(c, m) for c, m in zip(maps, masks)]
            for r, pr in zip(rows, probs):
                r['detected'] = bool(pr >= 0.5)
            per_seed[seed] = {'all': summarize(rows),
                              'detected': summarize([r for r in rows if r['detected']]),
                              'detection_rate': round(float(np.mean([r['detected'] for r in rows])), 4)}
            if seed == 0:
                cache[run] = {'files': [test[i][0].name for i in idx], 'maps': maps, 'probs': probs,
                              'masks': masks, 'paths': [test[i][0] for i in idx]}
            print(run, f's{seed}', per_seed[seed]['all'], 'detected', per_seed[seed]['detection_rate'], flush=True)
        base_rows_u = [{'pixel_auc': 0.5, 'pointing': float(m.mean()), 'lift': 1.0, 'iou': 0.0} for m in masks]
        base_rows_g = [scores(gauss, m) for m in masks]
        results[run] = {'protocol': protocol, 'model': model_name, 'input': inp, 'n_images': len(idx),
                        'seeds': per_seed,
                        'mean_over_seeds': {k: round(float(np.mean([s['all'][k]['mean'] for s in per_seed.values()])), 4)
                                            for k in ('pixel_auc', 'pointing', 'lift', 'iou')} if per_seed else None,
                        'median_over_seeds': {k: round(float(np.mean([s['all'][k]['median'] for s in per_seed.values()])), 4)
                                              for k in ('pixel_auc', 'lift')} if per_seed else None,
                        'baseline_uniform': summarize(base_rows_u),
                        'baseline_centred_gaussian': summarize(base_rows_g)}
    OUT.write_text(json.dumps(results, indent=1))
    print(f'saved {OUT}')

    if args.figure:
        draw_figure(args.figure, cache)


def draw_figure(runs, cache, n_examples=6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    names = {'random_raw/resnet18_pt_ela': 'Protocolo usual (P0)\nResNet-18 ImageNet, ELA',
             'grouped_norm/resnet18_pt_rgb': 'Protocolo P3\nResNet-18 ImageNet, RGB',
             'grouped_norm/resnet18_pt_ela': 'Protocolo P3\nResNet-18 ImageNet, ELA',
             'grouped_hist/resnet18_pt_rgb': 'Protocolo controlado (P4)\nResNet-18 ImageNet, RGB',
             'grouped_hist/resnet18_pt_ela': 'Protocolo controlado (P4)\nResNet-18 ImageNet, ELA'}
    common = set(cache[runs[0]]['files'])
    for r in runs[1:]:
        common &= set(cache[r]['files'])
    pos = {r: {f: k for k, f in enumerate(cache[r]['files'])} for r in runs}
    cands = []
    for f in sorted(common):
        ks = [pos[r][f] for r in runs]
        area = cache[runs[0]]['masks'][ks[0]].mean()
        if all(cache[r]['probs'][k] >= 0.5 for r, k in zip(runs, ks)) and 0.03 <= area <= 0.40:
            cands.append(f)
    picks = [cands[round(i * (len(cands) - 1) / (n_examples - 1))] for i in range(n_examples)] if len(cands) >= n_examples else cands
    red = LinearSegmentedColormap.from_list('red_alpha', [(0.86, 0.15, 0.15, 0.0), (0.86, 0.15, 0.15, 0.85)])

    cols = 2 + len(runs)
    fig, axes = plt.subplots(len(picks), cols, figsize=(2.3 * cols, 1.75 * len(picks)), squeeze=False)
    for row, f in enumerate(picks):
        k0 = pos[runs[0]][f]
        path = cache[runs[0]]['paths'][k0]
        mask = cache[runs[0]]['masks'][k0]
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB').resize((SIZE, SIZE), Image.BILINEAR))
        gray = np.asarray(Image.fromarray(rgb).convert('L'))
        axes[row, 0].imshow(rgb)
        axes[row, 1].imshow(mask, cmap='gray')
        for c, r in enumerate(runs):
            k = pos[r][f]
            ax = axes[row, 2 + c]
            ax.imshow(gray, cmap='gray', vmin=0, vmax=255)
            ax.imshow(cache[r]['maps'][k], cmap=red, vmin=0, vmax=1)
            ax.contour(mask, levels=[0.5], colors=['#00b8d4'], linewidths=0.9)
            auc = fast_auc(mask.ravel().astype(int), cache[r]['maps'][k].ravel())
            ax.text(3, 218, f"p={cache[r]['probs'][k]:.2f}  AUC={auc:.2f}", color='white', fontsize=6.5,
                    bbox=dict(facecolor='black', alpha=0.55, pad=1.2, linewidth=0))
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    titles = ['Imagem adulterada', 'Máscara de referência'] + [names.get(r, r) for r in runs]
    for ax, t in zip(axes[0], titles):
        ax.set_title(t, fontsize=7.5)
    fig.suptitle('Grad-CAM da classe adulterada (vermelho) e região adulterada (contorno ciano)', fontsize=9)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=200)
    print(f'saved {FIG} ({len(picks)} examples from {len(cands)} candidates)')


if __name__ == '__main__':
    main()
