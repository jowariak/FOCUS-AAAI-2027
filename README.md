# FOCUS on Contamination

**Geospatial Foundation Models and Hydrology-Informed Decision-Focused Learning for PFAS**

[Project website](https://jowariak.github.io/FOCUS-AAAI-2027/) · [Interactive PFAS map](https://pfasdashboard.netlify.app/) · [Earlier FOCUS preprint (pre-DFL)](https://arxiv.org/abs/2502.14894) · [Data](https://drive.google.com/drive/folders/1vS_7bhIf4jZSUP9UZ4tamWrc4jtM5HU_?usp=sharing)

FOCUS (**Framework for Environmental Contamination Under Sparse Supervision**) learns to map per- and polyfluoroalkyl substance (PFAS) contamination from environmental raster data and to predict PFOS-based fish-consumption recommendations. It combines (1) task-specific masked-autoencoder pretraining on environmental proxy rasters, (2) hydrology-informed confidence-weighted segmentation under sparse, expanded labels, and (3) an attention-based, hydrology-aware advisory head trained against an asymmetric downstream decision loss.

This repository accompanies the **AAAI 2027 AI for Social Impact** paper. Predictions are **screening-level estimates**, not substitutes for laboratory testing or official consumption advisories.

## Overview

| Component | Purpose |
| --- | --- |
| Environmental raster corpus | Land cover, discharger proximity, D8 flow direction and related environmental proxy bands |
| PFAS foundation encoder | Task-specific masked autoencoding followed by shared spatial features |
| Noise-aware segmentation | Pixel-confidence-weighted focal loss for expanded sparse measurements |
| Hydrological advisory attention | Attends to D8-connected river pixels, with learned flow-relation and network-step biases |
| Decision-focused head | Predicts species-conditioned PFOS concentration and differentiably converts it to allowable meals/month |
| Joint training | Shared encoder optimized using segmentation and asymmetric advisory-decision losses |

**Paper results (three-seed averages):** FOCUS reduced mean unsafe excess (meals/month) from **0.019 to 0.010** in 2008, **0.100 to 0.083** in 2019, and **0.195 to 0.122** in 2022 relative to the concentration-only ablation. Not every metric improves in every year: the 2019 mean asymmetric decision cost is slightly higher under FOCUS. See the paper for experimental protocols, variability and limitations.

## Code

| File | Description |
| --- | --- |
| `pretraining.py` | Task-specific masked-autoencoder pretraining |
| `main.py` | Train/evaluate joint segmentation and advisory branches; test context and loss ablations |
| `noise_masks.py` | Environmental confidence-prior mask generation |
| `patch_extraction.py` | Raster patch extraction and labels |
| `configs/normalization_2022.json` | **41-band 2022** raster normalization from the accompanying experiment script |
| `docs/index.html` | Static, GitHub Pages-compatible paper website |

The original research scripts used lab-specific directories; the public `main.py` exposes those inputs as CLI arguments. The supplied 2022 normalization file preserves the values in the shared 2022 experiment script. It is **not** appropriate for other years.

## Installation

A Linux environment with a CUDA-enabled PyTorch installation is recommended. **MMCV / MMSegmentation / timm versions must be mutually compatible** with the selected PyTorch and CUDA installation; check the relevant versions before installing.

```bash
conda create -n focus python=3.9
conda activate focus
# Install compatible PyTorch + torchvision for your GPU first.
pip install -U openmim
# Install a compatible mmcv-full (legacy) and mmsegmentation for the
# imports in main.py; see upstream compatibility documentation.
pip install -r requirements.txt
```

This code is research-oriented and has not been packaged with a fully pinned, reproducible lockfile. In particular, `requirements.txt` does not by itself install all deep-learning dependencies required by `main.py`.

## Data layout

```text
data/
  train/
    images_flowdir_arc/     # multiband *_merged.tif
    masks/                  # expanded *_mask.tif (0/1, 2=ignore)
    updated_masks_sparse/   # point-only *_mask.tif
    noise_masks/            # loss weight *_mask.tif
  test/
    images_flowdir_arc/
    masks/
    updated_masks_sparse/
    noise_masks/
fish_advisory_observations_2022.csv
```

Advisory CSV columns: `image_name,species,pfos_ng_g` (several species-level observations may share a patch). The sparse mask identifies the fish-sampling pixel.

Raster bands are **year-specific**: the paper reports 29, 33 and 41 channels for 2008, 2019 and 2022. D8 flow direction must be the final selected input band. The default built-in statistics in `main.py` correspond to **2008 only (29 bands)**. Supply `--normalization-json configs/normalization_2022.json` for 2022. For 2019, generate the appropriate JSON with keys `bands`, `mean`, `std` from training data; do **not** reuse other years' normalization.

## Train FOCUS (2022 example)

```bash
python main.py train \
  --data-root ./data \
  --train-subdir train --test-subdir test \
  --advisory-csv ./fish_advisory_observations_2022.csv \
  --normalization-json configs/normalization_2022.json \
  --pretrained /path/to/2022_mae_encoder_checkpoint.pth \
  --advisory-context-mode hydrologic \
  --max-upstream-steps 8 --max-downstream-steps 0 \
  --max-context-points 64 \
  --lambda-concentration 0 --lambda-decision 0.20 \
  --epochs 100 --batch-size 4 --seed 42 \
  --output-dir ./runs --run-name focus_2022_dfl_seed42
```

The command above uses the **upstream-only** context variant. For the upstream/downstream ablation set `--max-downstream-steps 2`. The context ablations also support `--advisory-context-mode local` and `euclidean` (with `--euclidean-radius 5`). Keep seed, split, bands and architecture fixed when comparing.

**Concentration-only control:** use `--lambda-concentration 0.20 --lambda-decision 0` rather than setting both weights to zero. The latter leaves the advisory head without a training signal.

**Important:** Check the EPA-methodology exposure assumptions (reference dose, body weight, meal size and relative source contribution) against the version of guidance being reproduced. The advisory output is a continuous screening estimate, not an official fish-advisory category.

## Evaluate and export predictions

```bash
python main.py eval \
  --data-root ./data \
  --advisory-csv ./fish_advisory_observations_2022.csv \
  --normalization-json configs/normalization_2022.json \
  --checkpoint ./runs/focus_2022_dfl_seed42.pth \
  --advisory-context-mode hydrologic \
  --max-upstream-steps 8 --max-downstream-steps 0 \
  --export-predictions-csv ./runs/2022_predictions.csv
```

The exported CSV contains paired **true and predicted PFOS concentrations**, **true and predicted allowable meals/month**, signed meal error and unsafe excess for each valid fish observation, with patch name, species ID and sampled pixel coordinates. If you use a year-specific nondetect substitution, supply `--nondetect-value ...` to exclude it from both the reported metrics and exported rows. Leave it unset when no such filtering is intended.

The saved raw and EMA checkpoints are separate; use the one corresponding to your reported experiment. The public CLI does not assume that training paths or model weights are present.

## Data availability

The publicly linked folder provides the Michigan high-resolution raster corpus and processed train/test resources described by the project. The continental-US raster archive is much larger (~30 TB) and is **not** included in GitHub. Access and release status may change; consult the [data folder](https://drive.google.com/drive/folders/1vS_7bhIf4jZSUP9UZ4tamWrc4jtM5HU_?usp=sharing) for currently available files.

## Website deployment

The paper website lives in [`docs/index.html`](docs/index.html). To publish it from this repository, open **Settings → Pages**, choose **Deploy from a branch**, select `main` and `/docs`, then save. After this branch is merged and Pages is enabled, the expected URL is `https://jowariak.github.io/FOCUS-AAAI-2027/`.

## Ethics and limitations

FOCUS was developed on U.S. monitoring data. Missing sources, noisy/uneven sampling and imperfect hydrological assumptions can cause incorrect maps or consumption estimates. Predictions should be interpreted alongside measured samples, model uncertainty and local regulatory guidance, not used as sole grounds for consumption or remediation decisions.

## Citation

Please cite the AAAI 2027 paper *FOCUS on Contamination: Geospatial Foundation Models and Hydrology-Informed Decision-Focused Learning for PFAS* by Khan et al. The [earlier FOCUS preprint](https://arxiv.org/abs/2502.14894) does not yet contain the newer decision-focused AAAI 2027 contribution. Use the final AAAI 2027 paper once its public PDF and citation metadata are available.
