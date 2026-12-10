# Experiment 02 — Custom CNN, ResNet-18 and Random Forest for CASIA2 tamper classification (RGB vs. ELA input)

- **Date:** 2026-11-27
- **Status:** complete.
- **Task:** binary image classification, *authentic* (label 0) vs. *tampered* (label 1), on CASIA v2.0.
- **Question:** How do a compact custom CNN, a standard ResNet-18 (from scratch and ImageNet-pretrained) and a Random Forest on handcrafted descriptors compare when they get the same data, split and preprocessing? Does ELA help all of them? Where do the networks look?
- **Related:** Experiment 01 (`01_vit_pretrained_rgb_vs_ela.md`) evaluates a pretrained ViT-B/16 with the same split and test set.

---

This report compares three families of models on the binary task of telling
authentic images from tampered ones in CASIA v2.0: a custom convolutional
network, torchvision's ResNet-18 (trained from scratch and fine-tuned from
ImageNet weights), and a Random Forest on handcrafted descriptors. Every model
is evaluated on RGB images and on Error Level Analysis (ELA) images, with the
same data split, the same preprocessing and the same test set. Grad-CAM is then
used to check where the two best ELA networks look, against the tampering masks.

## 1. Data

| | Authentic | Tampered | Total |
|---|---|---|---|
| CASIA v2.0 | 7,491 | 5,123 | 12,614 |
| Train (80%) | 5,993 | 4,098 | 10,091 |
| Validation (10%) | – | – | 1,261 |
| Test (10%) | 749 | 513 | 1,262 |

- Images are read from `data/CASIA2/Au` (label 0) and `data/CASIA2/Tp` (label 1);
  non-image files (`Thumbs.db`, `_list.txt`) are skipped.
- The split is stratified by label (`stratified_train_val_test_split`, seed 42),
  so all splits keep the 59/41 authentic/tampered ratio. All models use the
  same indices.
- Training batches (size 32) come from a stratified batch sampler, so each
  batch follows the class ratio of the training set.
- The tampering masks in `CASIA 2 Groundtruth` are used only for the Grad-CAM
  analysis (Section 5), never for training.

## 2. Preprocessing

All models consume the output of the same transform in `src/preprocessing.py`:

1. **Load** the image as RGB, or compute its **ELA map** (`utils/ela.py`): the
   full-resolution image is re-saved as JPEG at quality 90, the absolute
   per-pixel difference to the original is taken, and the result is brightened
   so that the largest difference maps to 255. ELA highlights regions whose
   compression error differs from the rest of the image.
2. **Resize** to 224×224 (bilinear; aspect ratio not preserved).
3. **Convert** to a float tensor in [0, 1].
4. Training only: **random horizontal flip** for the neural networks.

The ImageNet-pretrained ResNet-18 additionally normalises inputs with the
ImageNet mean and standard deviation, which its weights expect.

## 3. Models

### 3.1 Custom CNN (`src/cnn_model.py`)
Three convolutional blocks with 128, 256 and 512 filters. Each block is
Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2. These are followed by global
average pooling, dropout (p = 0.5) and a linear layer with 2 outputs.
**1.48 M parameters.**

### 3.2 ResNet-18 (torchvision)
The standard 18-layer residual network, with the final fully connected layer
replaced by a 2-class layer. **11.18 M parameters.** Two variants:
- **From scratch**: random initialisation.
- **Pretrained**: ImageNet-1k weights (`IMAGENET1K_V1`), all layers fine-tuned.

### 3.3 Training protocol (CNN and ResNet-18)
| | Custom CNN | ResNet-18 scratch | ResNet-18 pretrained |
|---|---|---|---|
| Optimiser | Adam, weight decay 1e-5 | Adam, weight decay 1e-5 | Adam, weight decay 1e-5 |
| Learning rate | 1e-3 | 1e-3 | 1e-4 |
| Epochs | 10 | 10 | 10 |
| Loss | cross-entropy | cross-entropy | cross-entropy |

After each epoch the model is scored on the validation set. The weights from
the epoch with the **lowest validation loss** are restored and evaluated once
on the full test set.

### 3.4 Random Forest on handcrafted descriptors (`descriptors/`)

**Feature extraction.** Descriptors are computed on exactly the same
224×224 tensors the networks receive. They are computed once for the RGB view
and once for the ELA view, and concatenated:

| Group | What it captures | Dimensions per view |
|---|---|---|
| Channel statistics | mean and standard deviation of R, G, B | 6 |
| HSV histogram | 8 bins for each of H, S, V, normalised | 24 |
| LBP histogram | uniform Local Binary Patterns (P = 8, R = 1), 10 bins, normalised | 10 |
| GLCM properties | gray-level co-occurrence matrix (32 levels, distances 1 and 3, averaged over 0°, 45°, 90°, 135°): contrast, dissimilarity, homogeneity, energy, correlation, ASM | 12 |
| HOG | 9 orientations, 16×16-pixel cells, 2×2-cell blocks | 6,084 |
| **Total** | | **6,136 per view, 12,272 for RGB + ELA** |

The feature matrix is cached in `descriptors/cache/features.npz`. Extraction is
parallelised with joblib on 8 CPU cores.

**Classifier.** `RandomForestClassifier` with 300 trees, `class_weight="balanced"`,
default `max_features="sqrt"` and `random_state=42`. Three forests are trained on
the training split: one on RGB descriptors, one on ELA descriptors, one on both.
The Random Forest has no epochs, so the validation split is only reported.

## 4. Results

All numbers are on the same 1,262-image test set. F1 is for the tampered class.

### 4.1 RGB input
| Model | Test accuracy | F1 |
|---|---|---|
| Custom CNN | 0.663 | 0.439 |
| ResNet-18 (scratch) | 0.711 | 0.668 |
| ViT-B/16 pretrained (separate recipe, see note) | 0.725 | 0.681 |
| Random Forest | 0.729 | 0.665 |
| **ResNet-18 (pretrained)** | **0.772** | **0.740** |

### 4.2 ELA input
| Model | Test accuracy | F1 |
|---|---|---|
| Random Forest (ELA) | 0.873 | 0.857 |
| Random Forest (RGB + ELA) | 0.872 | 0.854 |
| ViT-B/16 pretrained (separate recipe, see note) | 0.886 | 0.863 |
| Custom CNN | 0.903 | 0.886 |
| **ResNet-18 (pretrained)** | **0.917** | **0.903** |

Random Forest precision / recall: RGB 0.669 / 0.661, ELA 0.792 / 0.934,
RGB + ELA 0.796 / 0.920. Random Forest validation accuracy: RGB 0.729,
ELA 0.876, RGB + ELA 0.866.

Notes:
- The custom CNN and pretrained ResNet-18 on ELA were each trained twice. The
  other run gave 0.906 / F1 0.891 for the CNN and 0.921 / F1 0.902 for
  ResNet-18, so differences of about 0.5 point are within run-to-run variation.
  The tables report the runs whose weights are analysed in Section 5.
- The ViT was trained with its own recipe (AdamW, warm-up + cosine schedule,
  partially frozen backbone). It is listed for reference only; it reached a
  test ROC-AUC of 0.959.

### 4.3 Discussion

**ELA matters far more than the choice of model.** Every model gains 14–24
accuracy points when it is given ELA maps instead of RGB images. With RGB
input, the best model (pretrained ResNet-18) reaches 0.772. With ELA input,
even the Random Forest reaches 0.873.

**Custom CNN.** On RGB it is the weakest model (0.663). Its F1 of 0.439 shows
it labels most tampered images as authentic. On ELA it becomes competitive
(0.903), within about 1.5 points of pretrained ResNet-18 with 7.5× fewer
parameters. Its compact design is enough once ELA has made the useful signal
explicit, but it lacks the capacity or prior knowledge to find that signal in
raw RGB.

**ResNet-18.** ImageNet pretraining helps clearly: on RGB the pretrained model
beats the one trained from scratch by 6 points (0.772 vs 0.711), with the same
architecture and number of epochs. Pretrained ResNet-18 is the best model on
both inputs.

**Random Forest.** On RGB it beats both networks trained from scratch (0.729
vs 0.663 for the CNN and 0.711 for ResNet-18). With about 10k training images,
fixed texture descriptors are a strong baseline against networks that must
learn features from nothing. On ELA it trails the networks by 3–4 points, but
it has the highest tampered-class recall of all ELA models measured here
(0.934), at the cost of precision (0.792). Adding RGB descriptors to ELA does
not help (0.872 vs 0.873).

**Which descriptors the forest uses** (impurity importance, RGB + ELA forest):

| Group | Dims | RGB view | ELA view |
|---|---|---|---|
| Channel statistics | 6 | 0.002 | 0.065 |
| HSV histogram | 24 | 0.004 | 0.129 |
| LBP histogram | 10 | 0.008 | 0.032 |
| GLCM | 12 | 0.006 | 0.134 |
| HOG | 6,084 | 0.247 | 0.374 |
| **Total** | | **0.267** | **0.733** |

Three quarters of the importance falls on ELA descriptors. HOG gets the largest
share in total only because it has 6,084 dimensions. Per dimension, the
compact ELA descriptors are by far the most informative: ELA GLCM (11.2×10⁻³
per dimension) and ELA channel statistics (10.8×10⁻³) carry about 180× more
importance per dimension than ELA HOG (0.06×10⁻³). Global statistics of the
ELA map (how bright, how spread, how textured the compression residual is) do
most of the work. RGB colour and texture descriptors contribute almost nothing.

## 5. Grad-CAM localisation analysis

### 5.1 Method
Grad-CAM was computed for the **tampered** class on the two best ELA networks:
- **Custom CNN**: last convolutional layer, giving a 56×56 map.
- **Pretrained ResNet-18**: `layer4`, giving a 7×7 map.

Each map is upsampled to 224×224 (bilinear) and min-max normalised. Ground-truth
masks are resized with nearest-neighbour and binarised at 127. The analysis
covers the **495 tampered test images** that have a mask of matching size.

Metrics, per image, averaged:
- **Pixel-AUC**: how well the heatmap ranks tampered pixels above authentic ones (0.5 = random).
- **Pointing**: fraction of images whose heatmap maximum falls inside the mask.
- **Lift**: share of heatmap mass inside the mask divided by the mask's share of the image (1.0 = random; median reported).
- **IoU@0.5**: IoU between the mask and the heatmap thresholded at 0.5.

Two references: a uniform map (pixel-AUC 0.500, lift 1.00, pointing equal to
the mean mask area, 0.084) and a centred Gaussian blob.

### 5.2 Results
| | Detects (tampered) | Pixel-AUC mean | Pixel-AUC median | Pointing | Lift | IoU@0.5 |
|---|---|---|---|---|---|---|
| Uniform map | – | 0.500 | 0.500 | 0.084 | 1.00 | – |
| Centred Gaussian | – | 0.564 | 0.545 | 0.089 | 1.00 | 0.063 |
| Custom CNN (ELA) | 0.927 | 0.461 | 0.454 | 0.097 | 0.88 | 0.021 |
| ResNet-18 pretrained (ELA) | 0.954 | 0.677 | 0.751 | 0.208 | 1.44 | 0.104 |

For reference, Experiment 01 reports a median pixel-AUC of 0.835 for the
ViT-ELA gradient-weighted attention relevance, on 497 images with a slightly
different centre-prior baseline (0.563). The methods differ (Grad-CAM vs.
attention relevance), so the comparison is indicative only.

![Grad-CAM examples](figures/cnn_resnet_gradcam_examples.png)

*Rows: three best, two median and three worst images by custom-CNN pixel-AUC.
Columns: image, ELA input, ground-truth mask, custom-CNN Grad-CAM, ResNet-18
Grad-CAM. The mask outline is drawn in white.*

### 5.3 Discussion
- **The custom CNN classifies correctly without looking at the tampered region.**
  It detects 92.7% of these images, yet its heatmaps score below a uniform map
  (pixel-AUC 0.461, lift 0.88). Its attention is spread over high-texture edges
  across the whole image (worst rows of the figure). Its decision therefore
  comes from image-wide properties of the ELA map, not from the edited object.
  This agrees with the Random Forest importances, where global ELA statistics
  dominate.
- **ResNet-18 localises better but coarsely.** Its heatmap peak falls inside
  the mask 2.5× more often than chance (0.208 vs 0.084), and it puts 44% more
  heat on the tampered region than a uniform map. The 7×7 resolution limits
  precision: tampered regions cover only 3% of the image at the median
  (8.4% on average), and IoU stays at 0.10.
- **Good cases exist for both models** (top rows): small spliced objects with a
  clearly different ELA response, such as the bird or the person on the rocks,
  are highlighted sharply by the CNN.

High classification accuracy therefore does not imply localisation ability.
Models intended to point at the manipulated region should be evaluated, and
ideally trained, with the masks, for example with a segmentation head.

## 6. Reproducing

| Step | Where |
|---|---|
| Data loading, split, transforms, ELA | `src/preprocessing.py`, `utils/ela.py` |
| Custom CNN | `src/cnn_model.py`, `ipynb/00_experiment_with_model.ipynb` (RGB), `ipynb/01_experiment_with_ela.ipynb` (ELA) |
| Descriptor extraction | `python descriptors/extract_descriptors.py` (cores set by `N_JOBS`) |
| Random Forest | `descriptors/model.ipynb` |
| ViT | `src/vit_model.py` |

Environment: Python 3.14, PyTorch 2.14, torchvision 0.29, scikit-learn 1.9,
scikit-image 0.26, on 2× NVIDIA RTX A6000.
