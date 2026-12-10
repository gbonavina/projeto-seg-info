"""Generate every number, table and plot of the article from the result files.

Reads results/compression_audit.json, results/protocols/*/*.json,
results/history_eval/, results/gradcam_localization.json and writes

    paper/generated/numbers.tex      \\newcommand macros used in the text
    paper/generated/tab_*.tex        table bodies (rows only)
    paper/figures/fig_*.pdf          plots

so no number in the article is typed by hand. Numbers use the Brazilian
decimal comma. Missing results print as "--".

Usage: python scripts/paper_assets.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from protocol_report import fast_auc  # noqa: E402

GEN = ROOT / 'paper' / 'generated'
FIGS = ROOT / 'paper' / 'figures'
RES = ROOT / 'results'

PROTOCOLS = ['random_raw', 'grouped_raw', 'random_norm', 'grouped_norm', 'grouped_hist']
PROTO_LABEL = {'random_raw': 'P0', 'grouped_raw': 'P1', 'random_norm': 'P2',
               'grouped_norm': 'P3', 'grouped_hist': 'P4'}
MODELS = ['cnn', 'resnet18', 'resnet18_pt', 'vit', 'rf']
MODEL_LABEL = {'cnn': 'CNN própria', 'resnet18': 'ResNet-18 (do zero)', 'resnet18_pt': 'ResNet-18 (ImageNet)',
               'vit': 'ViT-B/16 (ImageNet)', 'rf': 'Random Forest'}
MODEL_SHORT = {'cnn': 'CNN', 'resnet18': 'ResNet-18 zero', 'resnet18_pt': 'ResNet-18 ImageNet',
               'vit': 'ViT-B/16', 'rf': 'Random Forest'}
INPUTS = ['rgb', 'ela', 'rgb+ela']
FIXED_Q = ['70', '80', '84', '90', '93', '95', '99']
# matplotlib default colour cycle (tab10), fixed per model
COLORS = {'cnn': 'C0', 'resnet18': 'C1', 'resnet18_pt': 'C2', 'vit': 'C3', 'rf': 'C4'}
INK, INK2, GRID = 'black', 'black', '0.7'


def br(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '--'
    return f'{x:.{d}f}'.replace('.', ',')


def pct(x, d=1):
    return '--' if x is None else f'{100 * x:.{d}f}'.replace('.', ',') + r'\%'


def load_runs():
    runs = defaultdict(list)
    for f in sorted((RES / 'protocols').glob('*/*.json')):
        r = json.loads(f.read_text())
        if r.get('checkpoint'):
            continue
        runs[(r['protocol'], r['model'], r['input'])].append(r)
    return runs


def stat(rs, fn):
    vals = [v for v in (fn(r) for r in rs) if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def cell(rs, fn, d=3, bold=False):
    m, s = stat(rs, fn)
    if m is None:
        return '--'
    txt = br(m, d) + (r'\,$\pm$\,' + br(s, d) if len(rs) > 1 else '')
    return r'\textbf{' + txt + '}' if bold else txt


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    audit = json.loads((RES / 'compression_audit.json').read_text())
    runs = load_runs()
    macros = {}

    # ------------------------------------------------------------ audit numbers
    mb = audit['metadata_baseline']
    macros['MetaAccRandom'] = pct(mb['random']['test']['accuracy'])
    macros['MetaAUCRandom'] = br(mb['random']['test']['roc_auc'])
    macros['MetaAccGrouped'] = pct(mb['grouped']['test']['accuracy'])
    macros['MetaAUCGrouped'] = br(mb['grouped']['test']['roc_auc'])
    lk = audit['leakage']
    macros['LeakTest'] = pct(lk['random']['test_vs_train']['share'])
    macros['LeakTestTp'] = pct(lk['random']['test_vs_train']['tampered_share'])
    macros['LeakTestAu'] = pct(lk['random']['test_vs_train']['authentic_share'])
    macros['GroupedDropped'] = str(lk['grouped']['sizes']['dropped'])
    gp = audit['global_ela_probe']
    macros['ProbeRawAUC'] = br(gp['grouped_raw']['roc_auc'])
    macros['ProbeNormAUC'] = br(gp['grouped_norm']['roc_auc'])
    macros['ProbeRawAUCRandom'] = br(gp['random_raw']['roc_auc'])
    macros['ProbeNormAUCRandom'] = br(gp['random_norm']['roc_auc'])

    rows = []
    for key, n in audit['composition'].items():
        cls, grp = [s.strip() for s in key.split('|')]
        cls = 'Autêntica' if cls == 'authentic' else 'Adulterada'
        grp = (grp.replace('jpeg', 'JPEG').replace('(uncompressed)', 'sem compressão')
               .replace('tiff', 'TIFF').replace('bmp', 'BMP').replace('<=', r'$\leq$').replace('>=', r'$\geq$'))
        rows.append(f'{cls} & {grp} & {n:,}'.replace(',', '.') + r' \\')
    (GEN / 'tab_composition.tex').write_text('\n'.join(rows) + '\n')

    # ------------------------------------------------------------ main tables
    for metric, fname in (('roc_auc', 'tab_auc.tex'), ('accuracy', 'tab_acc.tex'),
                          ('balanced_accuracy', 'tab_bacc.tex')):
        lines = []
        for model in MODELS:
            for inp in INPUTS:
                if not any(runs.get((p, model, inp)) for p in PROTOCOLS):
                    continue
                best = None
                cells = [cell(runs.get((p, model, inp), []), lambda r, m=metric: r['test'][m]) for p in PROTOCOLS]
                lines.append(f"{MODEL_LABEL[model]} & {inp.upper().replace('RGB+ELA', 'RGB+ELA')} & " +
                             ' & '.join(cells) + r' \\')
            lines.append(r'\addlinespace[2pt]')
        (GEN / fname).write_text('\n'.join(lines[:-1]) + '\n')

    # ------------------------------------------------------------ attack table (recall after re-saving)
    lines = []
    for proto in ('random_raw', 'grouped_hist'):
        for model in MODELS:
            for inp in ('ela', 'rgb'):
                rs = runs.get((proto, model, inp), [])
                if not rs:
                    continue
                before = stat(rs, lambda r: r['sweep']['stored']['recall'])[0]
                after = [stat(rs, lambda r, q=q: r['sweep'][q]['recall'])[0] for q in FIXED_Q]
                spec_after = [stat(rs, lambda r, q=q: r['sweep'][q]['specificity'])[0] for q in FIXED_Q]
                lines.append(f"{'Usual' if proto == 'random_raw' else 'Contr.'} & {MODEL_SHORT[model]} & {inp.upper()} & {pct(before)} & "
                             f"{pct(float(np.mean(after)))} & {pct(min(after))} & {pct(float(np.mean(spec_after)))}" + r' \\')
        lines.append(r'\midrule')
    (GEN / 'tab_attack.tex').write_text('\n'.join(lines[:-1]) + '\n')

    # key attack macros: ViT-ELA and ResNet-pt-ELA under the standard protocol
    for model, tag in (('vit', 'ViT'), ('resnet18_pt', 'ResNet')):
        rs = runs.get(('random_raw', model, 'ela'), [])
        if rs:
            before = stat(rs, lambda r: r['sweep']['stored']['recall'])[0]
            after = [stat(rs, lambda r, q=q: r['sweep'][q]['recall'])[0] for q in FIXED_Q]
            macros[f'Atk{tag}Before'] = pct(before)
            macros[f'Atk{tag}AfterMin'] = pct(min(after))
            macros[f'Atk{tag}AfterMax'] = pct(max(after))
            macros[f'Atk{tag}AfterMean'] = pct(float(np.mean(after)))

    # ------------------------------------------------------------ headline numbers per protocol
    for proto in PROTOCOLS:
        best = None
        for (p, model, inp), rs in runs.items():
            if p != proto:
                continue
            m = stat(rs, lambda r: r['test']['roc_auc'])[0]
            if m is not None and (best is None or m > best[0]):
                best = (m, model, inp, stat(rs, lambda r: r['test']['accuracy'])[0],
                        stat(rs, lambda r: r['test']['balanced_accuracy'])[0])
        tag = 'P' + ['Zero', 'One', 'Two', 'Three', 'Four'][PROTOCOLS.index(proto)]
        if best:
            macros[f'Best{tag}AUC'] = br(best[0])
            macros[f'Best{tag}Acc'] = br(best[3])
            macros[f'Best{tag}BAcc'] = br(best[4])
            macros[f'Best{tag}Model'] = f"{MODEL_LABEL[best[1]]} com {best[2].upper()}"
    # majority baselines
    macros['MajRandom'] = br(audit['metadata_baseline']['random']['majority_class_accuracy'])
    macros['MajGrouped'] = br(audit['metadata_baseline']['grouped']['majority_class_accuracy'])

    # ------------------------------------------------------------ history counterfactual table
    hist_lines = []
    for proto in ('random_raw', 'grouped_norm'):
        for model in MODELS[:-1]:
            for inp in ('rgb', 'ela'):
                files = sorted((RES / 'history_eval' / proto).glob(f'{model}_{inp}_s*.json'))
                if not files:
                    continue
                hs = [json.loads(f.read_text()) for f in files]
                a0 = stat(hs, lambda h: h['original']['roc_auc'])
                a1 = stat(hs, lambda h: h['history_matched']['roc_auc'])
                s0 = stat(hs, lambda h: h['original']['specificity'])
                s1 = stat(hs, lambda h: h['history_matched']['specificity'])
                hist_lines.append(f"{PROTO_LABEL[proto]} & {MODEL_SHORT[model]} & {inp.upper()} & {br(a0[0])} & {br(a1[0])} & "
                                  f"{pct(s0[0])} & {pct(s1[0])}" + r' \\')
        hist_lines.append(r'\midrule')
    (GEN / 'tab_history.tex').write_text('\n'.join(hist_lines[:-1]) + '\n' if hist_lines else '% pending\n')

    # ------------------------------------------------------------ Grad-CAM table
    gc_path = RES / 'gradcam_localization.json'
    if gc_path.exists():
        gc = json.loads(gc_path.read_text())
        lines = []
        first = True
        for run, v in gc.items():
            if not v.get('mean_over_seeds'):
                continue
            proto, mi = run.split('/')
            model, inp = mi.rsplit('_', 1)
            m, md = v['mean_over_seeds'], v['median_over_seeds']
            lines.append(f"{PROTO_LABEL[proto]} & {MODEL_SHORT[model]} & {inp.upper()} & {v['n_images']} & "
                         f"{br(m['pixel_auc'])} ({br(md['pixel_auc'])}) & {pct(m['pointing'])} & {br(m['lift'], 2)}" + r' \\')
        (GEN / 'tab_gradcam.tex').write_text('\n'.join(lines) + '\n')

    # ------------------------------------------------------------ prior-compression residual
    from src.casia2_meta import compression_table
    from src.preprocessing import collect_casia2_samples
    samples = collect_casia2_samples()
    info = {p.name: i for (p, _l), i in zip(samples, compression_table(samples))}

    def band(i):
        if i['compression'] != 'jpeg':
            return 'raw'
        q = i['quality']
        return 'low' if q <= 90 else 'qnt' if q == 93 else 'qnf' if q == 94 else 'high' if q >= 95 else 'other'

    for proto, tag in (('grouped_norm', 'PThree'), ('grouped_hist', 'PFour')):
        vals = defaultdict(list)
        for (p_, model, inp), rs in runs.items():
            if p_ != proto or model == 'rf':
                continue
            for r in rs:
                for f, l, pr in zip(r['test_files'], r['test_labels'], r['test_probs']['protocol']):
                    if l == 0:
                        vals[band(info[f])].append(pr)
        for b, name in (('low', 'Low'), ('qnt', 'QNT'), ('qnf', 'QNF'), ('high', 'High')):
            if vals[b]:
                macros[f'Resid{tag}{name}'] = br(float(np.mean(vals[b])), 2)

    # ------------------------------------------------------------ history-matched test summary
    hdeltas, sdeltas = [], []
    for f in (RES / 'history_eval').glob('*/*.json'):
        h = json.loads(f.read_text())
        hdeltas.append(h['history_matched']['roc_auc'] - h['original']['roc_auc'])
        sdeltas.append(h['history_matched']['specificity'] - h['original']['specificity'])
    if hdeltas:
        macros['HistN'] = str(len(hdeltas))
        macros['HistDAUCMin'] = br(min(hdeltas))
        macros['HistDAUCMax'] = br(max(hdeltas))
        macros['HistDAUCMean'] = br(float(np.mean(hdeltas)))
        macros['HistDSpecMean'] = pct(float(np.mean(sdeltas)))
        macros['HistNWorse'] = str(sum(d < -0.005 for d in hdeltas))

    # ------------------------------------------------------------ cross-dataset (Columbia)
    col_path = RES / 'cross_dataset' / 'columbia.json'
    if col_path.exists():
        col = json.loads(col_path.read_text())
        groups = defaultdict(list)
        for k, v in col['runs'].items():
            proto, tag = k.split('/')
            model, inp = tag.rsplit('_s', 1)[0].rsplit('_', 1)
            groups[(proto, model, inp)].append(v['metrics'])
            groups[(proto, 'all', inp)].append(v['metrics'])

        def cm(proto, model, inp, key):
            ms = groups.get((proto, model, inp), [])
            return float(np.mean([m[key] for m in ms])) if ms else None

        macros['ColAuth'] = str(col['n_authentic'])
        macros['ColTamp'] = str(col['n_tampered'])
        macros['ColChance'] = br(max(col['n_authentic'], col['n_tampered']) / (col['n_authentic'] + col['n_tampered']))
        for proto, tag in (('random_raw', 'PZero'), ('grouped_norm', 'PThree'), ('grouped_hist', 'PFour')):
            for inp in ('ela', 'rgb'):
                if cm(proto, 'all', inp, 'accuracy') is None:
                    continue
                T = f'Col{tag}{inp.upper()}'
                macros[T + 'Acc'] = br(cm(proto, 'all', inp, 'accuracy'))
                macros[T + 'AUC'] = br(cm(proto, 'all', inp, 'roc_auc'))
                macros[T + 'Recall'] = pct(cm(proto, 'all', inp, 'recall'), 0)
                macros[T + 'Spec'] = pct(cm(proto, 'all', inp, 'specificity'), 0)
            if cm(proto, 'resnet18_pt', 'rgb', 'roc_auc') is not None:
                macros[f'Col{tag}BestAUC'] = br(cm(proto, 'resnet18_pt', 'rgb', 'roc_auc'))
                macros[f'Col{tag}BestAcc'] = br(cm(proto, 'resnet18_pt', 'rgb', 'accuracy'))
        # P4 - P0 AUC per model, bootstrap 95% CI over images (seed-averaged probabilities)
        ycol = np.array(col['labels'])
        rng = np.random.default_rng(0)
        better = worse = tie = 0
        for model in MODELS[:-1]:
            for inp in ('rgb', 'ela'):
                pr = {}
                for proto in ('random_raw', 'grouped_hist'):
                    ps = [np.array(v['probs']) for k, v in col['runs'].items()
                          if k.startswith(proto + '/') and k.split('/')[1].rsplit('_s', 1)[0] == f'{model}_{inp}']
                    if ps:
                        pr[proto] = np.mean(ps, axis=0)
                if len(pr) < 2:
                    continue
                diffs = []
                for _ in range(2000):
                    i = rng.integers(0, len(ycol), len(ycol))
                    diffs.append(fast_auc(ycol[i], pr['grouped_hist'][i]) - fast_auc(ycol[i], pr['random_raw'][i]))
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                if lo > 0:
                    better += 1
                elif hi < 0:
                    worse += 1
                else:
                    tie += 1
                if model == 'resnet18_pt' and inp == 'rgb':
                    d = fast_auc(ycol, pr['grouped_hist']) - fast_auc(ycol, pr['random_raw'])
                    macros['ColBestDelta'] = '+' + br(d)
                    macros['ColBestDeltaLo'] = '+' + br(lo) if lo >= 0 else br(lo)
                    macros['ColBestDeltaHi'] = '+' + br(hi) if hi >= 0 else br(hi)
        names = ['nenhum', 'um', 'dois', 'três', 'quatro', 'cinco', 'seis', 'sete', 'oito']
        macros['ColNBetter'] = names[better]
        macros['ColNWorse'] = names[worse]
        macros['ColNTie'] = names[tie]
        ela_specs = [cm(p_, m, 'ela', 'specificity') for p_ in ('random_raw', 'grouped_norm', 'grouped_hist')
                     for m in MODELS[:-1] if cm(p_, m, 'ela', 'specificity') is not None]
        macros['ColELASpecMin'] = pct(min(ela_specs), 0)
        macros['ColELASpecMax'] = pct(max(ela_specs), 0)

        lines = []
        for model in MODELS[:-1]:
            for inp in ('rgb', 'ela'):
                cells = []
                for proto in ('random_raw', 'grouped_norm', 'grouped_hist'):
                    for key, f in (('roc_auc', br), ('recall', lambda x: pct(x, 0)), ('specificity', lambda x: pct(x, 0))):
                        v = cm(proto, model, inp, key)
                        cells.append(f(v) if v is not None else '--')
                lines.append(f'{MODEL_SHORT[model]} & {inp.upper()} & ' + ' & '.join(cells) + r' \\')
        (GEN / 'tab_columbia.tex').write_text('\n'.join(lines) + '\n')

    # ------------------------------------------------------------ clear-reading assets (usual vs controlled)
    USUAL, CTRL = 'random_raw', 'grouped_hist'
    lines = []
    for model in MODELS:
        for inp in INPUTS:
            if not runs.get((USUAL, model, inp)) and not runs.get((CTRL, model, inp)):
                continue
            c = [cell(runs.get((pr, model, inp), []), lambda r, m=m: r['test'][m])
                 for pr in (USUAL, CTRL) for m in ('accuracy', 'roc_auc')]
            lines.append(f"{MODEL_LABEL[model]} & {inp.upper()} & " + ' & '.join(c) + r' \\')
        lines.append(r'\addlinespace[2pt]')
    (GEN / 'tab_main.tex').write_text('\n'.join(lines[:-1]) + '\n')

    # ablation drops for the networks (mean AUC over seeds)
    def mauc(pr, model, inp):
        return stat(runs.get((pr, model, inp), []), lambda r: r['test']['roc_auc'])[0]
    nets = ['cnn', 'resnet18', 'resnet18_pt', 'vit']
    d_leak = [mauc(USUAL, m, 'ela') - mauc('grouped_raw', m, 'ela') for m in nets]
    d_comp = [mauc(USUAL, m, 'ela') - mauc('random_norm', m, 'ela') for m in nets]
    d_comp_rgb = [mauc(USUAL, m, 'rgb') - mauc('random_norm', m, 'rgb') for m in nets]
    macros['AblLeakELAMax'] = br(max(abs(x) for x in d_leak), 2)
    macros['AblCompELAMin'] = br(min(d_comp), 2)
    macros['AblCompELAMax'] = br(max(d_comp), 2)
    macros['AblCompRGBMax'] = br(max(d_comp_rgb), 2)
    macros['UsualELAAUCMin'] = br(min(mauc(USUAL, m, 'ela') for m in nets), 2)
    macros['UsualELAAUCMax'] = br(max(mauc(USUAL, m, 'ela') for m in nets), 2)
    macros['CtrlAccMin'] = br(min(stat(runs[(CTRL, m, i)], lambda r: r['test']['accuracy'])[0]
                                 for m in nets for i in ('rgb', 'ela') if runs.get((CTRL, m, i))), 2)
    macros['CtrlAccMax'] = br(max(stat(runs[(CTRL, m, i)], lambda r: r['test']['accuracy'])[0]
                                 for m in nets for i in ('rgb', 'ela') if runs.get((CTRL, m, i))), 2)
    for proto, tag in ((USUAL, 'Usual'), (CTRL, 'Ctrl')):
        for model, mt in (('resnet18_pt', 'ResPT'), ('vit', 'ViT'), ('resnet18', 'ResZero'), ('cnn', 'CNN')):
            for inp in ('rgb', 'ela'):
                rs = runs.get((proto, model, inp), [])
                if rs:
                    macros[f'{tag}{mt}{inp.upper()}AUC'] = br(stat(rs, lambda r: r['test']['roc_auc'])[0])
                    macros[f'{tag}{mt}{inp.upper()}Acc'] = br(stat(rs, lambda r: r['test']['accuracy'])[0])

    if col_path.exists():
        # Columbia, usual vs controlled only
        lines = []
        for model in MODELS[:-1]:
            for inp in ('rgb', 'ela'):
                cells = []
                for proto in (USUAL, CTRL):
                    for key, f in (('roc_auc', br), ('specificity', lambda x: pct(x, 0))):
                        v = cm(proto, model, inp, key)
                        cells.append(f(v) if v is not None else '--')
                lines.append(f'{MODEL_SHORT[model]} & {inp.upper()} & ' + ' & '.join(cells) + r' \\')
        (GEN / 'tab_columbia_simple.tex').write_text('\n'.join(lines) + '\n')

        # external validation: reported CASIA AUC vs CASIA without the shortcut vs Columbia
        lines, rep_e, est_e, col_e = [], [], [], []
        for model in nets:
            for inp in ('ela', 'rgb'):
                rs = runs.get((USUAL, model, inp), [])
                if not rs:
                    continue
                reported = stat(rs, lambda r: r['test']['roc_auc'])[0]
                estimated = float(np.mean([stat(rs, lambda r, q=q: r['sweep'][q]['roc_auc'])[0] for q in FIXED_Q]))
                colv = cm(USUAL, model, inp, 'roc_auc')
                lines.append(f'{MODEL_SHORT[model]} & {inp.upper()} & {br(reported)} & {br(estimated)} & {br(colv)}' + r' \\')
                if inp == 'ela':
                    rep_e.append(reported)
                    est_e.append(estimated)
                    col_e.append(colv)
        (GEN / 'tab_validation.tex').write_text('\n'.join(lines) + '\n')

        # usual vs controlled: CASIA test AUC next to Columbia AUC (slides)
        lines, gaps = [], {(pr, i): [] for pr in (USUAL, CTRL) for i in ('ela', 'rgb')}
        for model in nets:
            for inp in ('ela', 'rgb'):
                cells = []
                for pr in (USUAL, CTRL):
                    casia = stat(runs.get((pr, model, inp), []), lambda r: r['test']['roc_auc'])[0]
                    colv = cm(pr, model, inp, 'roc_auc')
                    cells += [br(casia), br(colv)]
                    gaps[(pr, inp)].append(casia - colv)
                lines.append(f'{MODEL_SHORT[model]} & {inp.upper()} & ' + ' & '.join(cells) + r' \\')
        (GEN / 'tab_validation_both.tex').write_text('\n'.join(lines) + '\n')
        for (pr, inp), g in gaps.items():
            macros[f"Gap{'Usual' if pr == USUAL else 'Ctrl'}{inp.upper()}"] = br(float(np.mean(g)), 2)
        macros['ValRepELA'] = br(float(np.mean(rep_e)), 2)
        macros['ValEstELA'] = br(float(np.mean(est_e)), 2)
        macros['ValColELA'] = br(float(np.mean(col_e)), 2)

        # usual vs controlled on Columbia with the same test preprocessing (both re-encoded)
        eq_path = RES / 'cross_dataset' / 'columbia_p0_norm.json'
        if eq_path.exists():
            eq = json.loads(eq_path.read_text())['runs']
            better = worse = tie = 0
            for model in nets:
                for inp in ('rgb', 'ela'):
                    a = [np.array(v['probs']) for k, v in eq.items() if k.split('/')[1].rsplit('_s', 1)[0] == f'{model}_{inp}']
                    b = [np.array(v['probs']) for k, v in col['runs'].items()
                         if k.startswith(CTRL + '/') and k.split('/')[1].rsplit('_s', 1)[0] == f'{model}_{inp}']
                    if not a or not b:
                        continue
                    pa, pb = np.mean(a, axis=0), np.mean(b, axis=0)
                    diffs = []
                    for _ in range(2000):
                        i = rng.integers(0, len(ycol), len(ycol))
                        diffs.append(fast_auc(ycol[i], pb[i]) - fast_auc(ycol[i], pa[i]))
                    lo, hi = np.percentile(diffs, [2.5, 97.5])
                    better += lo > 0
                    worse += hi < 0
                    tie += lo <= 0 <= hi
            macros['ColEqBetter'] = names[better]
            macros['ColEqWorse'] = names[worse]
            macros['ColEqTie'] = names[tie]

    # ------------------------------------------------------------ macros file
    out = ['% generated by scripts/paper_assets.py -- do not edit']
    for k, v in sorted(macros.items()):
        out.append(f'\\newcommand{{\\{k}}}{{{v}}}')
    (GEN / 'numbers.tex').write_text('\n'.join(out) + '\n')

    import shutil
    gc_fig = ROOT / 'experiments' / 'figures' / 'gradcam_shortcut_vs_controlled.png'
    if gc_fig.exists():
        shutil.copy(gc_fig, FIGS / 'fig_gradcam.png')
    figures(runs, audit)
    macros.update(confusion_figure(runs))
    slide_figures(runs, audit)
    out = ['% generated by scripts/paper_assets.py -- do not edit']
    for k, v in sorted(macros.items()):
        out.append(f'\\newcommand{{\\{k}}}{{{v}}}')
    (GEN / 'numbers.tex').write_text('\n'.join(out) + '\n')
    print(f'wrote {len(macros)} macros, tables and figures to {GEN} and {FIGS}')


def save(fig, name):
    """Save a figure as PDF (for the article) and 300-dpi PNG (for slides)."""
    fig.savefig(FIGS / f'{name}.pdf')
    (FIGS / 'png').mkdir(exist_ok=True)
    fig.savefig(FIGS / 'png' / f'{name}.png', dpi=300, facecolor='white')


def _style(ax):
    """Default matplotlib look: nothing to change."""
    return ax


def confusion_figure(runs):
    """2x2 confusion matrices: Columbia and the re-saving attack, usual vs controlled best model."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'legend.fontsize': 6.5,
                         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
    col_path = RES / 'cross_dataset' / 'columbia.json'
    if not col_path.exists():
        return {}
    col = json.loads(col_path.read_text())
    ycol = np.array(col['labels'])
    models = {'usual': ('random_raw', 'resnet18_pt_ela', 'Usual\nResNet-18 + ELA'),
              'ctrl': ('grouped_hist', 'resnet18_pt_rgb', 'Controlado\nResNet-18 + RGB')}

    def counts(y, probs_list):
        m = np.zeros((2, 2))
        for pr in probs_list:
            pred = (np.array(pr) >= 0.5).astype(int)
            for a in (0, 1):
                for b in (0, 1):
                    m[a, b] += np.sum((y == a) & (pred == b))
        return m

    mats = {}
    for key, (proto, tag, _t) in models.items():
        pcol = [v['probs'] for k, v in col['runs'].items() if k.startswith(proto + '/') and k.split('/')[1].rsplit('_s', 1)[0] == tag]
        mats[('columbia', key)] = counts(ycol, pcol)
        model, inp = tag.rsplit('_', 1)
        rs = runs.get((proto, model, inp), [])
        mats[('attack', key)] = counts(np.array(rs[0]['test_labels']), [r['test_probs']['84'] for r in rs])

    blue = LinearSegmentedColormap.from_list('seq_blue', ['#f4f8fd', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.55))
    rows = [('columbia', 'Columbia (tudo TIFF sem compressão)'), ('attack', 'CASIA re-salvo em JPEG q84 (ataque)')]
    for i, (scen, stitle) in enumerate(rows):
        for j, key in enumerate(('usual', 'ctrl')):
            ax = axes[i, j]
            m = mats[(scen, key)]
            frac = m / m.sum(axis=1, keepdims=True)
            ax.imshow(frac, cmap='Blues', vmin=0, vmax=1)
            for a in (0, 1):
                for b in (0, 1):
                    ax.text(b, a, f'{100 * frac[a, b]:.0f}%'.replace('.', ','), ha='center', va='center',
                            color='white' if frac[a, b] > 0.5 else 'black', fontsize=9)
            ax.set_xticks([0, 1], ['autênt.', 'adult.'])
            ax.set_yticks([0, 1], ['autênt.', 'adult.'] if j == 0 else ['', ''])
            if j == 0:
                ax.set_ylabel(stitle.replace(' (', '\n('), color=INK)
            if i == 0:
                ax.set_title(models[key][2], color=INK)
            if i == 1:
                ax.set_xlabel('classe prevista', color=INK2)

    fig.text(0.015, 0.5, 'classe verdadeira', rotation=90, va='center', color=INK2)
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    save(fig, 'fig_confusion')
    plt.close(fig)
    out = {}
    for (scen, key), m in mats.items():
        frac = m / m.sum(axis=1, keepdims=True)
        tag = ('Col' if scen == 'columbia' else 'Atk') + ('Usual' if key == 'usual' else 'Ctrl')
        out[f'CM{tag}AuAsTp'] = pct(frac[0, 1], 0)
        out[f'CM{tag}TpAsAu'] = pct(frac[1, 0], 0)
    return out


def slide_figures(runs, audit):
    """Figures used only by the slides (presentation/apresentacao.tex)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 9, 'legend.fontsize': 8,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8})

    # attack, wide: usual vs controlled side by side
    xs = ['stored', *FIXED_Q]
    xlab = ['orig.', *FIXED_Q]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), sharey=True)
    for ax, proto, title in ((axes[0], 'random_raw', 'Treinados no protocolo usual'),
                             (axes[1], 'grouped_hist', 'Treinados no protocolo controlado')):
        for model in MODELS:
            rs = runs.get((proto, model, 'ela'), [])
            if rs:
                ys = [stat(rs, lambda r, q=q: r['sweep'][q]['recall'])[0] for q in xs]
                ax.plot(range(len(xs)), ys, color=COLORS[model], marker='o', markersize=4, label=MODEL_SHORT[model])
        ax.set_xticks(range(len(xs)), xlab)
        ax.set_title(title)
        ax.set_xlabel('qualidade JPEG ao re-salvar o teste')
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel('adulteradas detectadas')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, 'slide_attack')
    plt.close(fig)

    # accuracy in the usual protocol vs the metadata-only rule
    names, vals, cols = [], [], []
    for model in MODELS:
        rs = runs.get(('random_raw', model, 'ela'), [])
        if rs:
            names.append(f'{MODEL_SHORT[model]} (ELA)')
            vals.append(stat(rs, lambda r: r['test']['accuracy'])[0])
            cols.append('C0')
    names.append('Regra só com metadados\n(nenhum pixel)')
    vals.append(audit['metadata_baseline']['random']['test']['accuracy'])
    cols.append('C3')
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    y = np.arange(len(names))
    ax.barh(y, vals, color=cols)
    for yi, v in zip(y, vals):
        ax.text(v + 0.005, yi, f'{100 * v:.1f}%'.replace('.', ','), va='center')
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.03)
    ax.set_xlabel('acurácia no teste do CASIA v2.0 (protocolo usual)')
    fig.tight_layout()
    save(fig, 'slide_metadata')
    plt.close(fig)


def figures(runs, audit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'legend.fontsize': 6.5,
                         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})

    # Fig. attack: tampered detection rate when every test image is re-saved at one quality
    control = 'grouped_hist' if any(k[0] == 'grouped_hist' and k[1] != 'rf' for k in runs) else 'grouped_norm'
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.3), sharex=True)
    xs = ['stored', *FIXED_Q]
    xlab = ['orig.', *FIXED_Q]
    for ax, proto, title in ((axes[0], 'random_raw', 'Treinados no protocolo usual'),
                             (axes[1], control, 'Treinados no protocolo controlado')):
        _style(ax)
        for model in MODELS:
            rs = runs.get((proto, model, 'ela'), [])
            if not rs:
                continue
            ys = [stat(rs, lambda r, q=q: r['sweep'][q]['recall'])[0] for q in xs]
            ax.plot(range(len(xs)), ys, color=COLORS[model], marker='o', markersize=4, label=MODEL_SHORT[model])
        ax.set_xticks(range(len(xs)), xlab)
        ax.set_title(title, color=INK)
        ax.set_ylabel('adulteradas detectadas', color=INK2)
        ax.set_ylim(0, 1.0)
    axes[1].set_xlabel('qualidade JPEG ao re-salvar o teste', color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, 'fig_attack')
    plt.close(fig)

    # Fig. ladder: grouped bars, AUC per evaluation setting, one bar per model; RGB and ELA panels
    meta_auc = audit['metadata_baseline']['grouped']['test']['roc_auc']
    ladder = ['random_raw', 'grouped_raw', 'random_norm', 'grouped_hist']
    ladder_lab = ['Usual', 'Sem vazamento\nde origem', 'Sem atalho de\ncompressão', 'Controlado\n(ambos)']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    width = 0.16
    for ax, inp, title in ((axes[0], 'rgb', 'Entrada RGB'), (axes[1], 'ela', 'Entrada ELA')):
        _style(ax)
        ax.axhline(meta_auc, color=INK2, linewidth=0.8, zorder=3)
        ax.text(len(ladder) - 0.5, meta_auc + 0.008, f'só metadados do arquivo ({br(meta_auc, 2)})', ha='right',
                va='bottom', color=INK2)
        present = [m for m in MODELS if any(runs.get((p, m, inp)) for p in ladder)]
        offsets = (np.arange(len(present)) - (len(present) - 1) / 2) * width
        for off, model in zip(offsets, present):
            means, stds = zip(*[stat(runs.get((p, model, inp), []), lambda r: r['test']['roc_auc']) for p in ladder])
            xs = np.arange(len(ladder)) + off
            heights = [(m - 0.5) if m is not None else 0 for m in means]
            ax.bar(xs, heights, width=width, bottom=0.5, color=COLORS[model], label=MODEL_SHORT[model], zorder=2)
            ax.errorbar(xs, [m if m is not None else np.nan for m in means],
                        yerr=[s if s is not None else 0 for s in stds], fmt='none', ecolor=INK2,
                        elinewidth=0.7, capsize=0, zorder=4)
        ax.set_xticks(range(len(ladder)), ladder_lab)
        ax.set_title(title, color=INK)
        ax.set_ylim(0.5, 1.06)
        ax.set_xlim(-0.55, len(ladder) - 0.45)
    axes[0].set_ylabel('ROC-AUC no teste (0,5 = acaso)', color=INK2)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, 'fig_ladder')
    plt.close(fig)

if __name__ == '__main__':
    main()
