# FOCUS on Contamination

**Geospatial Foundation Models and Hydrology-Informed Decision-Focused Learning for PFAS**

[Project website](https://jowariak.github.io/FOCUS-AAAI-2027/) · [Interactive PFAS map](https://pfas-dashboard.netlify.app/) · [Extended manuscript](https://arxiv.org/abs/2502.14894) · [Data](https://drive.google.com/drive/folders/1vS_7bhIf4jZSUP9UZ4tamWrc4jtM5HU_?usp=sharing)

FOCUS (**Framework for Environmental Contamination Under Sparse Supervision**) learns to map per- and polyfluoroalkyl substance (PFAS) contamination from environmental raster data and to predict PFOS-based fish-consumption recommendations. It combines (1) task-specific masked-autoencoder pretraining on environmental proxy rasters, (2) hydrology-informed confidence-weighted segmentation under sparse, expanded labels, and (3) an attention-based, hydrology-aware advisory head trained against an asymmetric downstream decision loss.

This repository accompanies the **AAAI 2027 AI for Social Impact** paper. Predictions are **screening-level estimates**, not substitutes for laboratory testing or official consumption advisories.

## Overview

| Component | Purpose |
| --- | --- |
| Environmental raster corpus | Land cover, D8 flow direction and related environmental proxy bands |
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
fish_advisory_observations.csv
```

## Train FOCUS (2022 example)

```bash
python main.py train \
  --data-root ./data \
  --train-subdir train --test-subdir test \
  --advisory-csv ./fish_advisory_observations_2022.csv \
  --normalization-json configs/normalization_2022.json \
  --pretrained /path/to/2022_mae_encoder_checkpoint.pth \
  --advisory-context-mode hydrologic \
  --max-upstream-steps 8 --max-downstream-steps 2 \
  --max-context-points 64 \
  --lambda-concentration 0 --lambda-decision 0.20 \
  --epochs 100 --batch-size 4 --seed 42 \
  --output-dir ./runs --run-name focus_2022_dfl_seed42
```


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


## Code and data availability

The FOCUS implementation is publicly available in this [GitHub repository](https://github.com/jowariak/FOCUS-AAAI-2027). The Michigan high-resolution environmental raster dataset and processed train/test data are available in the [data folder](https://drive.google.com/drive/folders/1vS_7bhIf4jZSUP9UZ4tamWrc4jtM5HU_?usp=sharing). Continental U.S.-scale raster data will be made available soon.

## Citation

If you use FOCUS in your research, please cite:

Khan, J., Friedman, A., Evans, S., Klein, R., Wang, R., Manz, K. E., Beins, K., Andrews, D. Q., and Bondi-Kelly, E. (2027). **FOCUS on Contamination: Geospatial Foundation Models and Hydrology-Informed Decision-Focused Learning for PFAS.** *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2027), AI for Social Impact Track.*

```bibtex
@inproceedings{khan2027focus,
  title     = {{FOCUS on Contamination: Geospatial Foundation Models and Hydrology-Informed Decision-Focused Learning for PFAS}},
  author    = {Khan, Jowaria and Friedman, Alexa and Evans, Sydney and Klein, Rachel and Wang, Runzi and Manz, Katherine E. and Beins, Kaley and Andrews, David Q. and Bondi-Kelly, Elizabeth},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {AI for Social Impact Track}
}
```

