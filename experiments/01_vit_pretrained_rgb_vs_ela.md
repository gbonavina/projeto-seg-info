# Experiment 01 — Pre-trained ViT-B/16 for CASIA2 tamper classification (RGB vs. ELA input)

- **Date:** 2026-11-27
- **Status:** complete (ViT side). The CNN baselines have **not** yet been evaluated with the same protocol (see §7).
- **Task:** binary image classification, *authentic* (label 0) vs. *tampered* (label 1), on CASIA v2.0.
- **Question:** Does an ImageNet-pre-trained Vision Transformer, fine-tuned with transfer learning, perform well on image-forgery detection? Does Error Level Analysis (ELA) as input help it, as it helps the CNN?

> **Note for the writing agent.** Every number here comes from the files listed in §10. §8 marks which claims the evidence supports and which it does not. Please respect those limits in the article. Numbers are rounded to 3 decimals; full precision is in the JSON files.

---

## 1. Summary

| Input | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| RGB | 0.725 | 0.644 | 0.723 | 0.681 | 0.800 |
| ELA | **0.886** | **0.842** | **0.885** | **0.863** | **0.959** |

*(Tampered = positive class. Test set = 1,262 images. Each run uses the checkpoint with the lowest validation loss.)*

- **ELA input helps a lot.** Swapping RGB input for ELA input raises test accuracy by **+16.1 points** and ROC-AUC from **0.80 to 0.96**, with the same model and training recipe.
- **ImageNet features alone do not transfer well to RGB forgery detection.** The RGB model overfits after epoch 2: train accuracy keeps rising to 0.88 while validation stays near 0.73–0.75.
- **The ViT learns to localize tampering without masks.** Its class-specific attention relevance overlaps the ground-truth tampered region: median pixel ROC-AUC 0.835 for ViT-ELA and 0.762 for ViT-RGB, against a 0.563 center-prior baseline, on 497 test images. Raw attention rollout does not localize. See §6.4 and Figures 1–3.
- **The ELA gain is not just a file-format shortcut.** 60% of tampered images are TIFF, and almost all authentic images are JPEG. Even so, the ELA model detects tampered *JPEG* images more accurately (0.942) than tampered *TIFF* images (0.846). See §6.3.

---

## 2. Dataset

**CASIA v2.0** (Dong, Wang & Tan, 2013), local copy under `data/CASIA2/{Au,Tp}`.

| Split | Total | Authentic | Tampered |
|---|---|---|---|
| All | 12,614 | 7,491 | 5,123 |
| Train (80%) | 10,091 | 5,993 | 4,098 |
| Validation (10%) | 1,261 | 749 | 512 |
| Test (10%) | 1,262 | 749 | 513 |

- **Split:** two-stage stratified `train_test_split` from scikit-learn, `seed=42` (`src/preprocessing.py::stratified_train_val_test_split`). This is the same split the CNN notebooks use.
- **Class balance:** 59.4% authentic / 40.6% tampered. A majority-class classifier would score **0.594** test accuracy; use that as the trivial baseline.
- **Batches:** a custom `StratifiedBatchSampler` keeps each batch's class ratio at about 19 authentic / 13 tampered for batch size 32.
- **Split level:** images were split one by one, not grouped by source image. A tampered image and the authentic image it was spliced from can land in different splits. This is a standard but optimistic protocol; mention it under limitations.

**File formats by class (important for interpreting ELA):**

| Class | .jpg | .tif | .bmp |
|---|---|---|---|
| Authentic | 7,437 | 0 | 54 |
| Tampered | 2,064 | 3,059 | 0 |

## 3. Input representations

Both representations are resized to 224×224 (bilinear, aspect ratio not preserved) and scaled to [0, 1]. Training applies random horizontal flips (p = 0.5). Inside the model, inputs are normalized with ImageNet mean/std, `(0.485, 0.456, 0.406)` and `(0.229, 0.224, 0.225)`.

- **RGB:** the image as stored, converted to 3-channel RGB.
- **ELA (Error Level Analysis)** (`utils/ela.py::compute_ela`):
  1. Re-save the RGB image as JPEG at quality 90 (in memory).
  2. Take the per-pixel absolute difference between the original and the re-saved image.
  3. Rescale brightness linearly so the maximum difference maps to 255.
  4. ELA runs at the original resolution, *before* resizing.

  The `scale` argument of `compute_ela` is unused; the output is normalized by its own maximum.

## 4. Model

`src/vit_model.py::ViTClassifier`

- **Backbone:** `torchvision.models.vit_b_16` with `ViT_B_16_Weights.IMAGENET1K_V1`. This is ViT-Base, patch size 16, 224 px input, 12 encoder blocks, hidden size 768, ImageNet-1k pre-training (Dosovitskiy et al., 2021). Its published ImageNet top-1 is 81.1%.
- **Head:** the 1000-class ImageNet head is replaced by `Dropout(0.1) → Linear(768, 2)`, initialized to zero.
- **Partial fine-tuning:** the patch embedding, positional embedding, class token and encoder blocks 1–8 are frozen. Blocks 9–12, the final LayerNorm and the head are trained.
  - Total parameters: **85,800,194**
  - Trainable parameters: **28,354,562** (33.0%)
- Both runs use the same architecture and hyperparameters. Only the input representation differs.

## 5. Training protocol

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate, head | 1e-3 |
| Learning rate, unfrozen backbone | 1e-5 |
| Weight decay | 0.05 (no decay on biases, LayerNorm, positional embedding, class token) |
| Schedule | linear warm-up for 1 epoch (from 1% of the LR), then cosine decay to 0, stepped per batch |
| Epochs | 10 |
| Batch size | 32 (stratified) |
| Loss | cross-entropy with label smoothing 0.1 (training only; validation and test use plain cross-entropy) |
| Gradient clipping | max L2 norm 1.0 |
| Precision | mixed (fp16 autocast + GradScaler) |
| Model selection | checkpoint with the lowest **validation loss** |
| Seed | 42 (split, sampler, `torch.manual_seed`) |
| Hardware | 1× NVIDIA RTX A6000 per run; shared server |
| Wall-clock | about 30–60 s per epoch, about 7 min per run |
| Software | Python 3.14.7, PyTorch 2.14.0 (CUDA 13.0), torchvision 0.29.0, scikit-learn 1.9.0, Pillow 12.3.0 |

**Implementation note (not a methodological change):** for speed, the decoded, resized (and, for ELA, transformed) images are cached once as uint8 tensors, and training reads them from memory (`scripts/train_vit.py`). The pixels match what `get_dataloaders` produces. Only the random flip is applied on the fly. Because training labels are smoothed, the reported **train loss** values have a floor near 0.2 and should not be compared with validation loss.

## 6. Results

### 6.1 Training curves

**ViT, RGB input**

| Epoch | Train loss* | Train acc. | Val loss | Val acc. |
|---|---|---|---|---|
| 1 | 0.617 | 0.673 | 0.545 | 0.719 |
| **2** | 0.541 | 0.749 | **0.513** | 0.738 |
| 3 | 0.493 | 0.790 | 0.529 | 0.744 |
| 4 | 0.461 | 0.816 | 0.531 | 0.739 |
| 5 | 0.436 | 0.830 | 0.549 | 0.752 |
| 6 | 0.416 | 0.847 | 0.557 | 0.738 |
| 7 | 0.402 | 0.862 | 0.563 | 0.719 |
| 8 | 0.390 | 0.871 | 0.574 | 0.732 |
| 9 | 0.381 | 0.879 | 0.577 | 0.727 |
| 10 | 0.376 | 0.885 | 0.575 | 0.726 |

**ViT, ELA input**

| Epoch | Train loss* | Train acc. | Val loss | Val acc. |
|---|---|---|---|---|
| 1 | 0.462 | 0.823 | 0.301 | 0.880 |
| 2 | 0.373 | 0.892 | 0.270 | 0.892 |
| 3 | 0.345 | 0.909 | 0.248 | 0.905 |
| 4 | 0.327 | 0.922 | 0.274 | 0.897 |
| 5 | 0.307 | 0.933 | 0.247 | 0.899 |
| 6 | 0.294 | 0.941 | 0.246 | 0.907 |
| **7** | 0.284 | 0.947 | **0.241** | 0.903 |
| 8 | 0.276 | 0.953 | 0.247 | 0.905 |
| 9 | 0.273 | 0.956 | 0.247 | 0.906 |
| 10 | 0.269 | 0.959 | 0.247 | 0.903 |

\*Train loss includes label smoothing. **Bold** = epoch of the selected checkpoint.

### 6.2 Test set (1,262 images, selected checkpoint)

| Metric | RGB | ELA |
|---|---|---|
| Accuracy | 0.725 | 0.886 |
| Precision (tampered) | 0.644 | 0.842 |
| Recall (tampered) | 0.723 | 0.885 |
| F1 (tampered) | 0.681 | 0.863 |
| ROC-AUC | 0.800 | 0.959 |

Confusion matrices (rows = true class, columns = predicted class):

| RGB | pred. authentic | pred. tampered |
|---|---|---|
| **authentic** (749) | 544 | 205 |
| **tampered** (513) | 142 | 371 |

| ELA | pred. authentic | pred. tampered |
|---|---|---|
| **authentic** (749) | 664 | 85 |
| **tampered** (513) | 59 | 454 |

Specificity (authentic correctly kept): RGB 0.726, ELA 0.887.

### 6.3 Accuracy by class and file format (test set)

This check tests the hypothesis that the model simply learns "TIFF ⇒ tampered", since authentic images are almost all JPEG.

| Group | n | RGB acc. | ELA acc. |
|---|---|---|---|
| Authentic .jpg | 743 | 0.734 | 0.887 |
| Authentic .bmp | 6 | 0.000 | 0.833 |
| Tampered .jpg | 207 | 0.758 | **0.942** |
| Tampered .tif | 306 | 0.699 | 0.846 |

**Interpretation:** a pure format shortcut would make tampered TIFFs easy and tampered JPEGs hard. The opposite happens: tampered JPEGs are the *easiest* group for the ELA model. This fits ELA's intended mechanism, which is detecting regions with a different JPEG compression history. The .bmp row has only 6 images; do not draw conclusions from it.

*(Numbers in this section come from a separate fp32 evaluation pass, `scripts/per_format_eval.py`. For RGB it differs from the AMP evaluation in §6.2 by one authentic image: 545 vs. 544 correct. ELA matches exactly.)*

### 6.4 Where does the ViT look? Attention maps vs. ground-truth masks

The models were trained **only with image-level labels**. They never saw a tamper mask. This section asks whether their attention still concentrates on the tampered region, using the CASIA2 ground-truth masks (`data/CASIA2/CASIA 2 Groundtruth/*_gt.png`) for evaluation only.

**Methods** (`scripts/attention_maps.py`). Both methods read the 12 self-attention layers and produce one 14×14 map per image, one cell per 16×16 patch. The map is bilinearly upsampled to the image's native resolution and normalized to [0, 1].

- **Gradient-weighted attention relevance** (Chefer, Gur & Wolf, 2021) is the main method. Starting from R = I, each layer updates R ← R + mean over heads of relu(∂y_tampered/∂A ⊙ A) · R. The map is the [CLS] row of R. It is **class-specific**: it highlights patches that pushed the prediction *towards "tampered"*.
- **Attention rollout** (Abnar & Zuidema, 2020) is shown for comparison. It multiplies the head-averaged, residual-corrected attention matrices across layers. It is **class-agnostic**: it shows where the [CLS] token gathers information from, regardless of the decision.
- **Localization score:** the per-image **pixel-level ROC-AUC** of the map against the binary mask, averaged over images. 0.5 = chance; 1.0 = every tampered pixel scores higher than every authentic pixel. As a baseline, a fixed **center prior** (a Gaussian centered on the image) is scored the same way. It controls for tampered regions tending to sit near the image center.
- **Images:** all tampered test images with a ground-truth mask: **497 of 513** (16 have no mask in CASIA2).
- **Implementation note:** `nn.MultiheadAttention` does not keep its returned attention weights on the autograd path. The script re-implements the attention computation with the layer's own weights. The resulting logits match the original model to within 4×10⁻⁷.

**Localization results (497 tampered test images)**

| Map | Mean AUC | Median AUC | Images with AUC > 0.5 |
|---|---|---|---|
| Center prior (baseline) | 0.563 | – | – |
| ViT-RGB, rollout | 0.552 | 0.568 | 60.0% |
| ViT-RGB, gradient-weighted | 0.699 | 0.762 | 75.9% |
| ViT-ELA, rollout | **0.355** | 0.301 | 25.6% |
| ViT-ELA, gradient-weighted | **0.764** | **0.835** | **84.7%** |

**By file format (mean AUC, gradient-weighted / rollout)**

| Group | n | Center prior | ViT-RGB | ViT-ELA |
|---|---|---|---|---|
| Tampered .jpg | 199 | 0.611 | 0.752 / 0.592 | 0.715 / 0.364 |
| Tampered .tif | 298 | 0.530 | 0.663 / 0.525 | 0.797 / 0.349 |

Restricting to the 439 images that ViT-ELA classified correctly changes little: ELA gradient-weighted mean AUC 0.772, RGB 0.711.

**Findings**

1. **Weakly supervised localization emerges.** Both models' class-specific relevance falls on the tampered region well above chance and above the center prior, although they were trained only on authentic/tampered labels. The ELA model localizes best: median AUC 0.835, above chance on 85% of images.
2. **Class-agnostic attention does not localize, and for ELA it points away from the forgery.** RGB rollout is no better than the center prior (0.552 vs. 0.563). ELA rollout scores *below* chance (0.355): the [CLS] token mostly gathers from *authentic* areas. One reading: the model builds a reference of the image's normal error level from the authentic background, and the gradient term picks out the patches that deviate from it. This is a hypothesis; the experiments here do not test it. In any case, the gradient-weighted map, not raw attention, should be used to explain the decision.
3. **Format interaction.** The ELA model localizes tampering in TIFF images (0.797) better than in JPEG images (0.715). The RGB model shows the opposite pattern (0.663 vs. 0.752). Note that this does not match the classification result in §6.3, where tampered JPEGs were *easier to detect* for the ELA model. Detecting a JPEG forgery and pointing at its exact location appear to be different difficulties.

**Figures** (`experiments/figures/`). Each row shows: tampered image | ground-truth mask | ELA input | ViT-RGB map | ViT-ELA map. Map panels show a grayscale image with red relevance overlaid; the cyan contour is the ground-truth region. Each map panel is labeled with p(tampered) and its AUC. Examples were picked **deterministically, not by score**: test images correctly detected by ViT-ELA with a mask covering 3–40% of the image, sorted by filename and sampled at even intervals (3 JPEG + 3 TIFF). The exact list is in `results/attention_figure_images.json`.

![Gradient-weighted attention relevance on tampered test images](figures/vit_attention_examples.png)

*Figure 1. Gradient-weighted attention relevance (class "tampered") for six tampered test images correctly detected by ViT-ELA.*

![Attention rollout on the same images](figures/vit_attention_rollout.png)

*Figure 2. Attention rollout (class-agnostic) on the same six images, for comparison with Figure 1.*

![Tampered images missed by ViT-ELA](figures/vit_attention_failures.png)

*Figure 3. Failure cases: tampered test images that ViT-ELA classified as authentic (p(tampered) < 0.5), selected the same way.*

**What the figures show** (row numbers count from the top; the exact image names are in the figure labels and in `results/attention_figure_images.json`):

- **Figure 1: clear hits.**
  - In the pasted-woman image (row 2), both models' relevance sits on the inserted person (AUC 0.96 RGB / 0.97 ELA).
  - In the pasted-boat image (row 1), both are also good (0.90 / 0.88).
  - In the copy-moved gull image (row 5, a `Tp_S` same-image forgery), ViT-ELA marks the copied gull (0.96). ViT-RGB also lights up the head of the *original* gull. That fits the RGB model reacting to image content (two identical objects) rather than to compression traces.
  - In the copy-moved apples image (row 6), only ViT-ELA finds the two pasted apples (0.88). ViT-RGB neither detects the forgery (p = 0.16) nor localizes it (0.55).
- **Figure 1: an honest miss.** Row 3 (tampered strip of sky/ridge at the top edge, 4% of the image): both maps spread over the white rocks and foliage instead (AUC 0.40 / 0.49), although both models classify the image correctly. Detection does not always come with correct localization.
- **Figure 2: rollout.** For ViT-ELA, rollout covers the *background* (water, sky, foliage) and leaves the pasted object comparatively dark. Examples: woman 0.16, gull 0.16, apples 0.15. This is the below-chance effect from the table, visible image by image. It is the main visual argument for using class-specific relevance rather than raw attention when explaining a ViT forgery detector.
- **Figure 3: failure cases.** In all three images ViT-ELA misses the forgery (p ≤ 0.10), yet its relevance still partly overlaps the tampered region (AUC 0.70, 0.62, 0.80). So the model finds a weak anomaly in the right place, but not enough to cross the decision threshold. On two of these three images (the pasted cow head and the copied flowers), ViT-RGB *does* detect the forgery (p = 0.78 and 0.75). The two inputs carry partly complementary evidence, which suggests fusing them in future work.

**For the article:** the quantitative table (497 images) is the evidence; the figures illustrate it. Figure 1 is the recommended main figure; Figure 2 works best as a side-by-side contrast with Figure 1 in a supplement or appendix. The PNGs are rendered at 200 dpi (about 3–7 MB each). For a print layout, Figure 1 can be cropped to the five columns of rows 2, 5 and 6 without losing the message, but say in the caption that rows were selected from the deterministic set.

## 7. Comparison with the CNN baselines (provisional)

The project compares three approaches: **CNN on RGB**, **CNN on ELA**, and **ViT**. The CNN numbers available today come from `ipynb/00_experiment_with_model.ipynb` and `ipynb/01_experiment_with_ela.ipynb`. They were **not** produced with the protocol above:

| Model | Params (trainable) | Val acc. (last epoch) | Test acc. reported in notebook |
|---|---|---|---|
| CNN (3 conv, 128/256/512), RGB | 1.48 M | 0.732 | 0.531 (single batch of 32 images) |
| CNN (same), ELA | 1.48 M | 0.910 | 0.844 (single batch of 32 images) |
| ViT-B/16, RGB | 28.4 M of 85.8 M | 0.726 (last) / 0.738 (selected) | **0.725 (full test set)** |
| ViT-B/16, ELA | 28.4 M of 85.8 M | 0.903 (last and selected) | **0.886 (full test set)** |

**Do not report the CNN test numbers in the article.** They are each computed on one batch of 32 images. Also, `CNN.fit` keeps a reference to the live `state_dict` instead of a copy, so the "best" model it returns is really the last epoch's. The CNNs need re-evaluation on the full 1,262-image test set with the same metrics before any CNN-vs-ViT claim. **Pending: Experiment 02.**

What can be said now, from validation accuracy only: with each input type, the ViT and the CNN reach **similar validation accuracy** (RGB about 0.73 for both; ELA about 0.90–0.91). The ViT has about 19× more trainable parameters and about 58× more total parameters. That is a fair observation about the *trend*, but not a ranking.

## 8. What the evidence supports

**Supported**
- ELA input clearly improves a pre-trained ViT over RGB input on CASIA2: +0.161 accuracy, +0.159 ROC-AUC, same split and recipe.
- The improvement is not explained by a simple JPEG-vs-TIFF shortcut (§6.3).
- With RGB input, the ImageNet-pre-trained ViT overfits quickly. Validation loss is lowest at epoch 2 and rises afterwards, while training accuracy keeps going up. ImageNet features describe image *content*. Tampering traces are low-level statistical artifacts that content features do not capture well.
- With ELA input, training is stable: validation loss levels off from epoch 3 on, at about 0.24–0.25.
- Weakly supervised localization: the gradient-weighted attention relevance of both ViTs ranks tampered pixels above authentic ones on most tampered test images (§6.4), even though no masks were used in training. Raw attention (rollout) does not; for ViT-ELA it is below chance.

**Not supported (yet)**
- "ViT outperforms CNN" or the reverse. The CNNs have not been evaluated on the same test set (§7).
- Statistical significance or robustness. Each configuration is **one run, one seed**. No confidence intervals or repeated seeds exist.
- That these hyperparameters are optimal. No tuning was done. The number of trainable blocks (4), the learning rates and the epoch count are reasonable defaults, not searched values.
- Generalization beyond CASIA2. No cross-dataset evaluation (e.g., Columbia, Coverage, NIST16) was performed.
- Localization *performance* comparable to segmentation methods. §6.4 shows coarse (14×14 patch) explanation maps scored by ROC-AUC. These are not segmentation masks; F1/IoU against masks was not computed, and the maps were not compared with any segmentation baseline.
- Any mechanism behind the below-chance ELA rollout (§6.4, finding 2). It is a hypothesis.

## 9. Limitations and threats to validity

1. **Single seed and single split.** The ±1–2 point epoch-to-epoch swings in validation accuracy (§6.1) show the level of noise to expect.
2. **Splits are not grouped by source image.** Related authentic/tampered pairs can leak across splits, which inflates scores for every model equally.
3. **Format and compression bias in CASIA2.** Tampered images are 60% TIFF, and authentic images are 99% JPEG. §6.3 argues against a trivial shortcut, but compression-history differences between the classes remain a known CASIA2 bias in the literature.
4. **Resizing to 224×224** throws away high-frequency detail that forgery traces depend on. This probably hurts the RGB model more than the ELA model, because ELA runs at full resolution before resizing.
5. **ELA is a fixed, hand-crafted transform** (quality 90). Other quality levels were not explored.
6. **Partial fine-tuning only** (last 4 of 12 blocks). Full fine-tuning and a linear probe (head only) were not tried.
7. **Explanation maps are coarse and method-dependent.** They have 16×16-pixel resolution, and the two attribution methods give opposite conclusions for ViT-ELA (§6.4). Figure examples are selected deterministically but are still only 9 images; the quantitative table is the evidence.

## 10. Reproducibility and artifacts

```bash
# from the repository root
python scripts/train_vit.py            # ViT, RGB  -> results/vit_rgb.json, models/best_vit_rgb_model.pth
python scripts/train_vit.py --ela      # ViT, ELA  -> results/vit_ela.json, models/best_vit_ela_model.pth
python scripts/per_format_eval.py      # §6.3      -> results/per_format_test.json
python scripts/attention_maps.py       # §6.4      -> experiments/figures/*.png, results/attention_localization.json
                                       #  (progress in stdout; per-image maps cached in data/cache/attention_records.pt;
                                       #   delete that file to recompute)
```

| File | Content |
|---|---|
| `src/vit_model.py` | `ViTClassifier`: model, partial freezing, training loop |
| `scripts/train_vit.py` | data caching, training, full-test evaluation |
| `scripts/per_format_eval.py` | per-class / per-format test accuracy |
| `results/vit_rgb.json`, `results/vit_ela.json` | arguments, parameter counts, per-epoch history, test metrics |
| `results/vit_rgb.log`, `results/vit_ela.log` | raw training logs |
| `results/per_format_test.json` | §6.3 table |
| `scripts/attention_maps.py` | attention rollout and gradient-weighted relevance, localization AUC, figures |
| `results/attention_localization.json` | §6.4 tables (overall, detected-only, by format) |
| `results/attention_figure_images.json` | filenames of the images in Figures 1–3 |
| `experiments/figures/vit_attention_examples.png` | Figure 1 |
| `experiments/figures/vit_attention_rollout.png` | Figure 2 |
| `experiments/figures/vit_attention_failures.png` | Figure 3 |
| `models/best_vit_rgb_model.pth`, `models/best_vit_ela_model.pth` | selected checkpoints (state_dict) |
| `data/cache/` | cached 224×224 uint8 tensors (gitignored, regenerated automatically) |

## 11. Suggested next experiments

1. **Experiment 02:** evaluate the CNN-RGB and CNN-ELA checkpoints on the full test set with the same metrics, after fixing the `state_dict` copy in `CNN.fit`, so the three-way comparison is valid.
2. Repeat every configuration with 3–5 seeds and report mean ± std.
3. ViT ablation over trainable blocks: 0 (linear probe), 4, and 12 (full fine-tune).
4. Grouped split by source image, to measure how much leakage inflates the scores.
5. Cross-dataset test (train on CASIA2, test on Columbia or Coverage).
6. Turn the relevance maps into binary masks (threshold sweep) and report pixel F1/IoU, to compare with the localization literature. Also compare against Grad-CAM on the CNN-ELA model.

## 12. References

- Dosovitskiy, A. et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
- Dong, J., Wang, W., Tan, T. *CASIA Image Tampering Detection Evaluation Database.* IEEE ChinaSIP 2013.
- Abnar, S., Zuidema, W. *Quantifying Attention Flow in Transformers.* ACL 2020. (Attention rollout.)
- Chefer, H., Gur, S., Wolf, L. *Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers.* ICCV 2021. (Gradient-weighted attention relevance.)
- Krawetz, N. *A Picture's Worth… Digital Image Analysis and Forensics.* Black Hat Briefings 2007. (Error Level Analysis.)
- torchvision `ViT_B_16_Weights.IMAGENET1K_V1`: https://pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html
