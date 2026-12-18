# Predicting and Simulating Facial Cosmetic Procedures from a Single Photo

Code for the MSc thesis of Yasaman Khosravi Fard (Persian Gulf University, supervisor Dr. Habib Rostami) and the accompanying article *Localizing the Surgical Change*.

From one frontal face photo the system

1. **Part 1** predicts which of 12 cosmetic procedures are associated with the face (rejuvenation, forehead botox, smile line botox, jaw reshaping, cheek filler, blepharoplasty, rhinoplasty, face lift, chin filler, face slimming, lip filler, under eye filler), and
2. **Part 2** simulates the face after those procedures by editing its StyleGAN2 W⁺ code and keeping the change inside a landmark mask of each procedure's region.

The labels record procedures that were **performed**, not procedures a face **needs**. The output is a research prototype, not medical advice.

The code is built on [pixel2style2pixel (pSp)](https://github.com/eladrich/pixel2style2pixel); the pSp encoder, StyleGAN2 generator and DINOv2 are used frozen.

## Data

The dataset (2,256 before/after pairs with 12 procedure labels) is **not released**, because the photos show real patients. This repository contains no face images. The scripts expect this layout:

```
<DATA_DIR>/face.xlsx              labels: one row per pair, 12 yes/no columns
<DATA_DIR>/before_RGB_crops/      aligned 256 × 256 before photos (1b.jpg, 2b.jpg, ...)
<DATA_DIR>/after_RGB_crops/       aligned 256 × 256 after photos
```

`final_try/split_manifest.csv` gives the fixed split used for all reported results (1,580 train / 338 validation / 338 test, by row of `face.xlsx`).

## Setup

Python 3.10 with a CUDA GPU (the experiments used an RTX 2080 Ti):

```
pip install -r requirements.txt
```

Download into `pretrained_models/`:

| File | Source | Used for |
|---|---|---|
| `psp_ffhq_encode.pt` | [pSp releases](https://github.com/eladrich/pixel2style2pixel#pretrained-models) | pSp encoder and the StyleGAN2 FFHQ generator it contains |
| `model_ir_se50.pth` | same page (auxiliary models) | identity similarity metric |
| `shape_predictor_68_face_landmarks.dat` | [dlib](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) (unzip) | alignment and edit masks |

DINOv2 ViT-B/14 is downloaded automatically through `torch.hub` on first use.

**Paths.** Every script has a `SETTINGS`/paths block at the top. Set `REPO` to this folder and `DATA_DIR` / `DATA_ROOT` / `EXCEL_FILE` / `BEFORE_DIR` to your data, and set the paths in `configs/paths_config.py`. Then run each script directly (`python <script>.py`).

## Run order and what each script produces

| Step | Script | Output / article section |
|---|---|---|
| 0 | `scripts/align_all_parallel.py` | FFHQ alignment of raw photos to 256 × 256 (§3) |
| 1 | `final_try/make_split_indices.py` | `final_try/split_indices.pt` from the manifest. **Run once first.** |
| 2 | `final_try/stats/dataset_stats.py` | dataset statistics, positives per split, duplicate before photos (§3) |
| 3 | `training/training_mapper/12 different ops/extract_psp_wplus_pairs.py` | raw pSp W⁺ codes of all before/after pairs (cache used by Part 2) |
|   | `…/verify_paired_wplus_reconstructions.py` | optional check that the cached codes decode correctly |
| 4 | `final_try/operation_predictor_v3/operation_predictor_v3.py` | **Part 1**: features (pSp W⁺, DINOv2 full face + region crop, photo and mirror), 5-fold cross-validation × 3 seeds, logistic-regression blend, thresholds, one-time test evaluation (§4.1, §6.1) |
| 5 | `…/stage1/train_conditional_wplus_mapper_stage1.py` | Stage 1 latent mapper (§4.2) |
|   | `…/stage2/shared_encoder_12_head_operation_gated_wplas_residual_mapper.py` | Stage 2 operation-gated mapper (§4.2) |
| 6 | `final_try/mapper_v4/mapper_v4_step1.py` | ridge edit directions and split-half reliability (§4.3) |
| 7 | `final_try/mapper_v4/step2/mapper_v4_step2_generate_evaluate.py` | masked edits; localization, identity, movement toward the real after face, landmark changes, label control on validation and test (§6.2–6.4) |
| 8 | `final_try/thesis_extra_output/thesis_final_outputs.py` | end-to-end results with predicted procedures, classifier bootstrap intervals, per-procedure AP, strength series (§6.1, §6.5) |
| 9 | `final_try/article_extra_output/thesis_bootstrap_intervals.py` | paired bootstrap intervals for Part 2 and end to end (§5.2, §6) |
| 10 | `final_try/article_extra_output/article_extra_numbers.py` | fallback-mask count and statistical layer-selection comparison (§4.3) |
| 11 | `final_try/thesis_extra_output/thesis_extra_output.py` | software versions, crop boxes, mask figure, reliability matrix |
| — | `final_try/article_extra_output/run_full_pipeline.py` | demo: photo → predicted procedures → simulated after face |

The test set is evaluated once: the scripts write `TEST_ALREADY_EVALUATED.json` and refuse to evaluate the test set again.

## Included results

Result tables (CSV/JSON, no images) from the runs reported in the article:

- `final_try/operation_predictor_v3/`: configuration, thresholds, out-of-fold and test predictions and metrics
- `final_try/v3_legacy/`: the earlier single-split protocol reported as "legacy" in the article
- `final_try/mapper_v4/`: direction reliability, per-face and summary Part 2 metrics on validation and test
- `final_try/thesis_outputs/final_extra/`: end-to-end metrics, per-procedure AP and bootstrap intervals
- `final_try/article_extra_output/article_extra_numbers.txt`

Model weights, cached features and W⁺ codes are not included.

## Third-party code and licenses

- pSp encoder and training utilities: MIT, © Elad Richardson, Yuval Alaluf (`LICENSE`)
- StyleGAN2 PyTorch port by rosinality and the other components listed in `licenses/`
- FFHQ alignment (`scripts/align_all_parallel.py`): adapted from NVlabs/ffhq-dataset by lzhbrian
- DINOv2 (Meta AI) via `torch.hub`; dlib facial landmarks

## Citation

If you use this code, please cite the article (details to be added on publication) and pSp:

```
@InProceedings{richardson2021encoding,
  author = {Richardson, Elad and Alaluf, Yuval and Patashnik, Or and Nitzan, Yotam and Azar, Yaniv and Shapiro, Stav and Cohen-Or, Daniel},
  title = {Encoding in Style: a StyleGAN Encoder for Image-to-Image Translation},
  booktitle = {CVPR},
  year = {2021}
}
```
