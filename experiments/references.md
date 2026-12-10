# Literature notes (collected 2026-12-10)

BibTeX keys refer to `experiments/references.bib`. Entries marked *verify* there
came from search results and need their metadata checked before submission.

## Reported CASIA v2 image-level results

None of these papers controls file format or JPEG quality, and none groups the
split by source image. On our audit (`results/compression_audit.json`), a
depth-3 tree that reads only the file's format and JPEG quality reaches **97.5%
accuracy / AUC 0.99**. That is inside this range without looking at a pixel.

| Key | Method | Reported on CASIA v2 | Protocol notes |
|---|---|---|---|
| `nagm2024elacnn` | ELA + small CNN | 94.14% test accuracy (99.05% train), precision 94.1%, recall 94.07% | random split |
| `elamobilenet2025` | ELA + MobileNetV2 | 93.1% with ELA, 76.41% without; k-fold F1 96.83% | k-fold |
| `joshi2022ela` | VGG-19, Inception-V3, ResNet-152-V2, Xception, EfficientNet-V2L on ELA | (numbers not checked) | |
| `iieta_mobilenet` | lightweight MobileNet CNN | 99.37% (v1.0: 99.23%) | |
| VGG/DenseNet comparison (in search results, source to locate) | VGG16 / VGG19 | 95.90% / 93.85% | |
| Alahmadi et al. (cited via a review; to locate) | LBP + DCT + SVM | 97.50% | |
| Shilpa et al. (cited via a review; to locate) | DCT AC statistics | >98% detection rate | |
| `rota2016badteacher` | CNN | state of the art at the time | |

## The one paper that addresses the shortcut: `mandala2026format`

arXiv 2607.06615, 7 Jul 2026, single author, preprint (no venue).

- Finds the **container confound**: 60% of tampered images are TIFF, no authentic image is TIFF.
  Metadata-only baselines: `is_tiff` AUC 0.798; width + height + aspect + file size 0.919; all metadata 0.924.
- "Controlled" protocol: **JPEG-only subset** (7,437 authentic + 2,064 tampered), 5-fold stratified CV
  → AUC 0.990 with 405 handcrafted features (multi-scale ELA, cross-quality ratios, …) + gradient boosting.
  Source-aware GroupKFold (group = *first* source id only, 897 groups) → AUC 0.976.
  Re-encoding everything at q95 → 0.952; q85 → 0.835; q75 → 0.842.
- **Does not examine JPEG quality.** Our check (`compression_audit`, this session):
  on its JPEG-only protocol, a decision tree on the stored JPEG quality alone gets
  **AUC 0.992, accuracy 0.981**, at least as good as its 405 features. Authentic JPEGs are mostly
  q84/q90; tampered JPEGs are 92% q93. Its grouping ignores the second source of 1,098 tampered JPEGs.
  Its pattern under re-encoding (q95 keeps most of the score, q85/q75 lose it) is what a
  quality shortcut predicts: re-encoding above the original qualities preserves their traces.
- External test (trained on CASIA JPEG-only): Columbia AUC 0.708, CoMoFoD 0.499.

## Candidate second datasets

| Key | Content | Notes |
|---|---|---|
| `hsu2006columbia` | 183 authentic + 180 spliced, uncompressed TIFF | no format confound; tiny; ELA has no JPEG history to read |
| `mahfoudi2019defacto` | MSCOCO-based, ~105k splicing, ~19k copy-move, ~25k inpainting, ~40k face morphing, with masks | file format not verified; audit before use |
| `kwon2022catnet` | tampCOCO, compRAISE (Kaggle, research licence) | all JPEG; authentic counterpart pipeline to check |
| `novozamsky2020imd2020` | 2,010 real-life manipulated images + originals, masks | realistic, hard, mixed formats |

## Background and methods

`dong2013casia` (dataset), `krawetz2007ela` (ELA), `dosovitskiy2021vit`, `he2016resnet`,
`abnar2020rollout`, `selvaraju2017gradcam`, `blondel2008louvain` (grouped split),
`geirhos2020shortcut` (shortcut learning framing), `pedregosa2011sklearn`.

## Links

- Nagm et al.: https://pmc.ncbi.nlm.nih.gov/articles/PMC11323046/
- ELA + MobileNetV2: https://doaj.org/article/bd2617f4301744d6a0d4917eba158213
- Joshi & Gupta: https://arxiv.org/pdf/2211.15196
- IIETA MobileNet: https://iieta.org/download/file/fid/151581
- Mandala 2026: https://arxiv.org/html/2607.06615v1
- DEFACTO: https://defactodataset.github.io
- CAT-Net: https://github.com/IDLabMedia/CAT-Net
- IMD2020: https://openaccess.thecvf.com/content_WACVW_2020/papers/w4/Novozamsky_IMD2020_A_Large-Scale_Annotated_Dataset_Tailored_for_Detecting_Manipulated_Images_WACVW_2020_paper.pdf
- Columbia: https://www.ee.columbia.edu/ln/dvmm/downloads/AuthSplicedDataSet/dlform.html
- Dataset index (IMDLBenCo): https://scu-zjz.github.io/IMDLBenCo-doc/imdl_data_model_hub/data/IMDLdatasets.html
- Rota et al. ICPR 2016: https://projet.liris.cnrs.fr/imagine/pub/proceedings/ICPR-2016/media/files/0917.pdf
