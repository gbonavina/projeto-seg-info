# Experiment 03 — How much of CASIA2 tamper detection is a compression shortcut?

- **Date:** 2026-12-10
- **Status:** in progress — methods written; results to be filled from `results/protocols_summary.json`,
  `results/history_eval/`, `results/native/`.
- **Question:** Experiments 01 and 02 report 0.87–0.92 test accuracy with ELA input, and ELA adds
  14–24 points over RGB. Are these numbers driven by tampering traces, or by how CASIA2 files were
  stored? What is left once storage and source leakage are controlled?
- **Supersedes:** §6.3 of Experiment 01 ("the ELA gain is not just a file-format shortcut"). That
  argument does not hold: see §2.2.

> **Note for the writing agent.** Every number in this report comes from the files listed in §9.
> Literature numbers and citation keys are in `experiments/references.md` / `references.bib`.

---

## 1. Summary

*(to be written from the results)*

## 2. Audit of CASIA v2.0 (`scripts/compression_audit.py` → `results/compression_audit.json`)

### 2.1 The stored compression differs by class

JPEG quality is estimated from each file's luminance quantization table: the closest libjpeg
quality, compared on sorted tables (`src/casia2_meta.py::estimate_jpeg_quality`; mean absolute fit
error ≤ 4.4 for every file).

| Class | Stored as | n |
|---|---|---|
| Authentic | JPEG q ≤ 84 | 4,557 |
| Authentic | JPEG q85–92 | 2,046 |
| Authentic | JPEG q93–94 | 706 |
| Authentic | JPEG q ≥ 95 | 128 |
| Authentic | BMP (uncompressed) | 54 |
| Tampered | TIFF (uncompressed) | 3,059 |
| Tampered | JPEG q93–94 | 1,935 |
| Tampered | JPEG q ≥ 95 | 127 |
| Tampered | JPEG q85–92 | 2 |

Most common single qualities: authentic q84 (4,089), q90 (1,992), q94 (629); tampered JPEG q93
(1,896, i.e. 92% of tampered JPEGs), q99 (127).

### 2.2 A classifier that never sees a pixel

A depth-3 decision tree on two features of the file — *is it JPEG* and *its JPEG quality* — trained
on the training split and evaluated on the test split:

| Split | Test accuracy | Balanced accuracy | ROC-AUC |
|---|---|---|---|
| Random (Experiments 01/02) | **0.975** | 0.976 | 0.989 |
| Grouped by source (§3.1) | **0.976** | 0.975 | 0.992 |

The learned rule is: uncompressed → tampered; JPEG q93 → tampered; any other quality → authentic.
It beats every model of Experiments 01 and 02 (best: ResNet-18 pretrained on ELA, 0.917).

On the JPEG-only subset proposed as a format-controlled protocol by Mandala (2026,
`mandala2026format`; 7,437 authentic + 2,064 tampered JPEGs), the same tree on JPEG quality alone
reaches ROC-AUC 0.992 and accuracy 0.981 under 5-fold stratified CV — at least as high as the 0.990
that paper reports with 405 handcrafted features. Removing the TIFF files does not remove the
compression shortcut.

**Why §6.3 of Experiment 01 is wrong.** It argued that a format shortcut would make tampered TIFFs
easy and tampered JPEGs hard, and observed the opposite. But tampered JPEGs are almost all q93
while authentic JPEGs are q84/q90: a *quality* shortcut makes tampered JPEGs the easiest group.
The observation is evidence for the shortcut, not against it.

### 2.3 Global ELA statistics

Mean absolute ELA residual |x − JPEG90(x)| at full resolution, by group: authentic q85–92 0.28,
authentic q ≤ 84 1.22, authentic q93–94 1.97, authentic q ≥ 95 3.21; tampered q93–94 1.51,
tampered TIFF 1.57. The residual level is set mostly by the stored quality. A logistic regression on
five global statistics of this residual (mean, std, 50/90/99th percentiles) reaches ROC-AUC 0.733
(random split) / 0.742 (grouped) on images as stored, and 0.509 / 0.559 after label-independent
re-encoding (§3.2).

### 2.4 Source leakage in the random split

Tampered images name their authentic sources (`Tp_D_CND_M_N_ani00018_sec00096_00138` uses
`Au_ani_00018` and `Au_sec_00096`). In the random split of Experiments 01/02, **55.4% of test images
share a source image with a training image: 98.8% of tampered test images and 25.6% of authentic
ones** (validation: 53.5%).

## 3. Protocols

### 3.1 Grouped split (`src/casia2_meta.py::grouped_train_val_test_split`)

Nodes are authentic-image ids, each tampered image is an edge between its two sources (a
self-loop for copy-move). Plain connected components put 30.2% of the dataset into one component,
because some authentic images are reused as sources up to 44 times. The graph is therefore cut into
Louvain communities (`blondel2008louvain`, resolution 2.0, seed 42). `StratifiedGroupKFold` (10 folds)
assigns communities to folds; the fold whose tampered share is closest to the dataset's becomes
test, the next validation, the rest training (the choice looks at labels only). A tampered image
whose two sources fall in different splits is dropped: 96 images (1.9% of tampered).

| | Train | Val | Test | Dropped |
|---|---|---|---|---|
| Images | 10,108 | 1,203 | 1,207 | 96 |
| Tampered share | 0.407 | 0.376 | 0.379 | 1.0 |
| Test/val images sharing a source with train | – | 0 | 0 | – |

The majority-class accuracy on the grouped test set is 0.621 (random split: 0.594).

### 3.2 Compression normalization (`src/pipeline.py`)

Every image of both classes is decoded and re-encoded as JPEG at a quality drawn uniformly from
70–95, independently of its label, before the RGB or ELA view is computed. Evaluation images get one
quality fixed by a hash of the file name; training images get a different quality in each of five
pre-rendered variants, used in turn across epochs. The drawn quality is independent of the label
(χ² p ≥ 0.09 for every variant; mean 82.4 vs 82.5) and uncorrelated across variants (r = −0.006).

### 3.3 Compression-history matching (`src/pipeline.py::history_prequality`)

Normalization replaces the last compression but not the one before it (§5.x). CASIA2 tampered
images are composites of authentic JPEGs, stored either as JPEG (40.3%, 92% of them at q93) or as
uncompressed TIFF (59.7%). Under history matching, each authentic image is first re-saved as JPEG
with probability 0.403, at a quality drawn from the tampered JPEGs' quality distribution, and is
otherwise kept as stored (which corresponds to the TIFF path: decoded JPEG saved losslessly). The
draw uses a BLAKE2 hash of the file name with a per-variant salt. Then normalization (§3.2) is
applied. Tampered images are unchanged.

### 3.4 The protocol ladder

| Protocol | Split | Re-encoding | History matching | Removes |
|---|---|---|---|---|
| `random_raw` | random | – | – | nothing (Experiments 01/02) |
| `grouped_raw` | grouped | – | – | source leakage |
| `random_norm` | random | ✓ | – | stored format and last quality |
| `grouped_norm` | grouped | ✓ | – | both |
| `grouped_hist` | grouped | ✓ | ✓ | both + prior-compression history |

`random_raw` reproduces the Experiment 01 test tensors bit for bit (both views), and the
Experiment 02 descriptors exactly.

## 4. Models and training (`scripts/run_protocol.py`, `scripts/rf_protocol.py`)

Same models and recipes as Experiments 01/02, at 224×224, 10 epochs, the checkpoint with the lowest
validation loss evaluated once on test; seeds 0, 1, 2 (the split is fixed, seed 42):

| Model | Init | Optimizer | Params |
|---|---|---|---|
| Custom CNN (128-256-512) | random | Adam 1e-3, wd 1e-5 | 1.48 M |
| ResNet-18 | random | Adam 1e-3, wd 1e-5 | 11.2 M |
| ResNet-18 | ImageNet | Adam 1e-4, wd 1e-5 | 11.2 M |
| ViT-B/16 (last 4 blocks trained) | ImageNet | AdamW, warm-up + cosine, label smoothing 0.1 | 85.8 M (28.4 M trainable) |
| Random Forest (300 trees) on 6,136 descriptors per view | – | – | – |

Mixed precision (fp16 autocast) for all networks.

### 4.1 Diagnostics recorded for every model

- **Compression sweep:** the test set re-encoded at one fixed quality for every image
  (70, 80, 84, 90, 93, 95, 99) and as stored. The *compression gap* is the AUC under the protocol
  minus the mean AUC over the fixed-quality sweep.
- **History-matched test:** authentic test images given tampered-like compression history (§3.3),
  then the model's own protocol.
- **Quality-matched subset:** test images stored as JPEG q93–94 in both classes.
- **Per-group accuracy** by class × stored compression.

## 5. Results

*(to fill)*

## 6. Round 2: native resolution (`scripts/run_native.py`)

Fixed before seeing test results: no resizing (images turned to landscape by transpose, random
256×384 crops in training, tiled evaluation with probabilities averaged over tiles), a fresh JPEG
quality at every load, 15 epochs, ViT fine-tuned end to end with positional embeddings resized to the
16×24 patch grid, and a decision threshold chosen on validation (maximum balanced accuracy), reported
next to 0.5.

## 7. What the evidence supports / does not support

*(to fill)*

## 8. Limitations

*(to fill)*

## 9. Reproducibility

```bash
python scripts/compression_audit.py                 # §2  -> results/compression_audit.json
python scripts/run_protocol.py --prepare            # render cached views (~45 GB in data/cache/protocols)
python scripts/run_all.py                           # §5  -> results/protocols/<protocol>/<model>_<input>_s<seed>.json
python scripts/run_all.py --protocols grouped_hist
python scripts/rf_protocol.py                       # Random Forest, all protocols
python scripts/eval_history.py                      # history-matched test of round-1 checkpoints
python scripts/run_all.py --round native            # §6  -> results/native/grouped_hist/
python scripts/protocol_report.py                   # tables -> results/protocols_summary.json
```
