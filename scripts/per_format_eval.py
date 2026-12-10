"""Per-class / per-file-format test accuracy for the trained ViT checkpoints. Writes results/per_format_test.json."""
import sys, json, torch
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1]); sys.path.insert(0, '.')
torch.set_num_threads(2)
from collections import defaultdict
from src.preprocessing import collect_casia2_samples, stratified_train_val_test_split
from src.vit_model import ViTClassifier
s = collect_casia2_samples()
_, _, te = stratified_train_val_test_split([l for _, l in s])
test = [s[i] for i in te]
out = {}
for tag in ('vit_rgb', 'vit_ela'):
    d = torch.load(f'data/cache/casia2_test_{tag[4:]}_224_seed42.pt')
    assert d['paths'] == [str(p) for p, _ in test]
    m = ViTClassifier(pretrained=False); m.load_state_dict(torch.load(f'models/best_{tag}_model.pth')); m.cuda().eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(test), 64):
            preds.append(m(d['images'][i:i+64].cuda().float() / 255).argmax(1).cpu())
    preds = torch.cat(preds).tolist()
    g = defaultdict(lambda: [0, 0])
    for (p, l), pr in zip(test, preds):
        k = f"{'tampered' if l else 'authentic'}{p.suffix.lower()}"
        g[k][0] += int(pr == l); g[k][1] += 1
    out[tag] = {k: {'correct': c, 'n': n, 'acc': round(c / n, 4)} for k, (c, n) in sorted(g.items())}
print(json.dumps(out, indent=1))
json.dump(out, open('results/per_format_test.json', 'w'), indent=2)
