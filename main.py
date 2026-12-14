"""
FOCUS segmentation + decision-focused learning (DFL) for PFOS fish advisories.

Two branches share one temporal-ViT encoder:

  1. Segmentation branch (unchanged FOCUS pathway): binary surface-water /
     contamination mask, trained with a noise-weighted focal loss.
  2. Advisory branch: predicts PFOS concentration (ng/g wet weight) at the
     observed fish-sampling pixel, conditioned on species and on an
     attention-weighted summary of hydrologically connected context pixels.
     Concentrations are mapped to allowable meals/month through the EPA
     non-cancer consumption-limit equation, and the decision loss penalizes
     over-recommendation (unsafe) more heavily than under-recommendation.

All filesystem locations are supplied at runtime; nothing is hard-coded.

Data layout expected under --data-root:

    <data-root>/
        <train-subdir>/
            <image-subdir>/        *_merged.tif   (multiband rasters)
            <label-subdir>/        *_mask.tif     (expanded binary mask)
            <sparse-label-subdir>/ *_mask.tif     (sampled pixels; 2 = unobserved)
            <noise-mask-subdir>/   *_mask.tif     (per-pixel loss weights)
        <test-subdir>/
            ... same four subdirectories ...

Advisory CSV schema (one row per fish record; several rows may share an image):

    image_name,species,pfos_ng_g

The sampled pixel location comes from the sparse mask, not from the CSV.
The sparse mask's binary value (0 or 1) is irrelevant to the advisory branch;
only "!= ignore" marks an actual sampling location.

Example:

    python main.py train \
        --data-root /path/to/data \
        --advisory-csv /path/to/fish_advisory_observations.csv \
        --pretrained /path/to/masked_autoencoder.pth \
        --output-dir ./runs --run-name focus_dfl_hydrologic

    python main.py eval \
        --data-root /path/to/data \
        --advisory-csv /path/to/fish_advisory_observations.csv \
        --checkpoint ./runs/focus_dfl_hydrologic.pth \
        --nondetect-value 3.783021279
"""

from __future__ import annotations

import argparse
import json
import glob
import logging
import os
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from mmcv.cnn import ConvModule
from mmcv.runner import load_checkpoint
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from timm.models.layers import to_2tuple
from timm.models.vision_transformer import Block
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("focus_dfl")


# ============================================================
# Dataset conventions
# ============================================================

IMAGE_SUFFIX = "_merged.tif"
MASK_SUFFIX = "_mask.tif"

# Label value marking "no supervision here" in both the dense and sparse masks.
IGNORE_LABEL = 2

# The D8 flow-direction raster is the final band of each image stack.
D8_BAND_INDEX = -1

# ArcGIS Pro D8 encoding: direction code -> (row offset, column offset).
ARCGIS_D8_OFFSETS: Dict[int, Tuple[int, int]] = {
    1: (0, 1),      # East
    2: (1, 1),      # Southeast
    4: (1, 0),      # South
    8: (1, -1),     # Southwest
    16: (0, -1),    # West
    32: (-1, -1),   # Northwest
    64: (-1, 0),    # North
    128: (-1, 1),   # Northeast
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_logging(log_file: Optional[Path] = None) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


# ============================================================
# Segmentation metrics
# ============================================================


def f_score(precision: torch.Tensor, recall: torch.Tensor, beta: float = 1.0):
    """F-beta score from precision and recall."""
    return (1 + beta ** 2) * (precision * recall) / ((beta ** 2 * precision) + recall)


def intersect_and_union(
    pred_label: np.ndarray,
    label: np.ndarray,
    num_classes: int,
    ignore_index: int,
):
    """Per-image intersection/union histograms, skipping ignored pixels."""
    pred_label = torch.from_numpy(np.asarray(pred_label))
    label = torch.from_numpy(np.asarray(label))

    valid = label != ignore_index
    pred_label = pred_label[valid]
    label = label[valid]

    intersect = pred_label[pred_label == label]

    area_intersect = torch.histc(
        intersect.float(), bins=num_classes, min=0, max=num_classes - 1
    )
    area_pred_label = torch.histc(
        pred_label.float(), bins=num_classes, min=0, max=num_classes - 1
    )
    area_label = torch.histc(
        label.float(), bins=num_classes, min=0, max=num_classes - 1
    )
    area_union = area_pred_label + area_label - area_intersect

    return area_intersect, area_union, area_pred_label, area_label


def total_intersect_and_union(results, gt_seg_maps, num_classes: int, ignore_index: int):
    totals = [torch.zeros((num_classes,), dtype=torch.float64) for _ in range(4)]
    for result, gt_seg_map in zip(results, gt_seg_maps):
        areas = intersect_and_union(result, gt_seg_map, num_classes, ignore_index)
        for total, area in zip(totals, areas):
            total += area
    return tuple(totals)


def total_area_to_metrics(
    total_area_intersect,
    total_area_union,
    total_area_pred_label,
    total_area_label,
    beta: float = 1.0,
    nan_to_num: Optional[float] = None,
):
    """IoU / accuracy / precision / recall / F-score from accumulated areas."""
    ret = OrderedDict()
    ret["aAcc"] = total_area_intersect.sum() / total_area_label.sum()
    ret["IoU"] = total_area_intersect / total_area_union
    ret["Acc"] = total_area_intersect / total_area_label

    precision = total_area_intersect / total_area_pred_label
    recall = total_area_intersect / total_area_label
    ret["Precision"] = precision
    ret["Recall"] = recall
    ret["Fscore"] = torch.tensor(
        [f_score(p, r, beta) for p, r in zip(precision, recall)]
    )

    ret = {name: value.numpy() for name, value in ret.items()}
    if nan_to_num is not None:
        ret = {
            name: np.nan_to_num(value, nan=nan_to_num) for name, value in ret.items()
        }
    return ret


def evaluate_segmentation(
    predictions,
    labels,
    num_classes: int = 2,
    ignore_index: int = IGNORE_LABEL,
    beta: float = 1.0,
):
    """Aggregate IoU / F-score / precision / recall over a prediction stack."""
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()

    areas = total_intersect_and_union(predictions, labels, num_classes, ignore_index)
    return total_area_to_metrics(*areas, beta=beta)


# ============================================================
# Positional embeddings
# ============================================================


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000 ** omega

    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_3d_sincos_pos_embed(embed_dim: int, grid_size, cls_token: bool = False):
    """Factorized (t, h, w) sin-cos embedding, returned as (L, D)."""
    assert embed_dim % 16 == 0
    t_size, h_size, w_size = grid_size

    w_embed_dim = embed_dim // 16 * 6
    h_embed_dim = embed_dim // 16 * 6
    t_embed_dim = embed_dim // 16 * 4

    w_pos = get_1d_sincos_pos_embed_from_grid(w_embed_dim, np.arange(w_size))
    h_pos = get_1d_sincos_pos_embed_from_grid(h_embed_dim, np.arange(h_size))
    t_pos = get_1d_sincos_pos_embed_from_grid(t_embed_dim, np.arange(t_size))

    w_pos = np.tile(w_pos, (t_size * h_size, 1))
    h_pos = np.tile(np.repeat(h_pos, w_size, axis=0), (t_size, 1))
    t_pos = np.repeat(t_pos, h_size * w_size, axis=0)

    pos_embed = np.concatenate((w_pos, h_pos, t_pos), axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


# ============================================================
# Backbone, neck, decode heads
# ============================================================


class PatchEmbed(nn.Module):
    """Frames of 2D images to patch embedding (3D version of timm's PatchEmbed)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 1,
        tubelet_size: int = 1,
        in_chans: int = 29,
        embed_dim: int = 1024,
        norm_layer: Optional[type] = None,
        flatten: bool = True,
        bias: bool = True,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.grid_size = (
            num_frames // tubelet_size,
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        )
        self.num_patches = int(np.prod(self.grid_size))
        self.flatten = flatten

        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size[0], patch_size[1]),
            stride=(tubelet_size, patch_size[0], patch_size[1]),
            bias=bias,
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # B,C,T,H,W -> B,L,C
        return self.norm(x)


# Paper Sec. 4.2: the pretrained ViT processes environmental proxy rasters,
# rather than raw optical satellite imagery. Its tokens feed both FOCUS heads.
class TemporalViTEncoder(nn.Module):
    """ViT encoder that accepts a temporal (frame) dimension."""

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        num_frames: int = 1,
        tubelet_size: int = 1,
        in_chans: int = 29,
        embed_dim: int = 768,
        depth: int = 24,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        norm_layer: type = nn.LayerNorm,
        pretrained: Optional[str] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_frames = num_frames
        self.pretrained = pretrained

        self.patch_embed = PatchEmbed(
            img_size, patch_size, num_frames, tubelet_size, in_chans, embed_dim
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False
        )

        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_3d_sincos_pos_embed(
            self.pos_embed.shape[-1], self.patch_embed.grid_size, cls_token=True
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        self.apply(self._init_weights)
        if isinstance(self.pretrained, str):
            logger.info("Loading pretrained encoder weights from %s", self.pretrained)
            load_checkpoint(self, self.pretrained, strict=False, map_location="cpu")

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]

        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        for blk in self.blocks:
            x = blk(x)

        return (self.norm(x),)


class Norm2d(nn.Module):
    """LayerNorm over the channel dimension of an NCHW tensor."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.ln(x)
        return x.permute(0, 3, 1, 2).contiguous()


class UpBlock(nn.Module):
    """2x bilinear upsample -> 3x3 conv -> norm -> GELU."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)
        self.norm = Norm2d(c_out)
        self.act = nn.GELU()

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.act(self.norm(self.conv(x)))


class ConvTransformerTokensToEmbeddingNeck(nn.Module):
    """Reshape ViT tokens to a feature map and upsample 16x (16x16 -> 256x256)."""

    def __init__(
        self,
        embed_dim: int,
        output_embed_dim: int,
        Hp: int = 16,
        Wp: int = 16,
        drop_cls_token: bool = True,
        num_upsample_blocks: int = 4,
    ):
        super().__init__()
        self.drop_cls_token = drop_cls_token
        self.Hp = Hp
        self.Wp = Wp

        self.stem = nn.Sequential(
            nn.Conv2d(embed_dim, output_embed_dim, kernel_size=1, bias=False),
            Norm2d(output_embed_dim),
            nn.GELU(),
        )
        self.ups = nn.Sequential(
            *[
                UpBlock(output_embed_dim, output_embed_dim)
                for _ in range(num_upsample_blocks)
            ]
        )

    def forward(self, x):
        x = x[0]
        if self.drop_cls_token:
            x = x[:, 1:, :]

        B, _, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, self.Hp, self.Wp)
        return (self.ups(self.stem(x)),)


class FCNHead(BaseDecodeHead):
    """Standard mmseg FCN decode head."""

    def __init__(
        self,
        num_convs: int = 2,
        kernel_size: int = 3,
        concat_input: bool = True,
        dilation: int = 1,
        **kwargs,
    ):
        assert num_convs >= 0 and dilation > 0 and isinstance(dilation, int)
        self.num_convs = num_convs
        self.concat_input = concat_input
        self.kernel_size = kernel_size
        super().__init__(**kwargs)

        if num_convs == 0:
            assert self.in_channels == self.channels

        self.norm_cfg = dict(type="BN", requires_grad=True)
        conv_padding = (kernel_size // 2) * dilation

        convs = []
        for i in range(num_convs):
            in_channels = self.in_channels if i == 0 else self.channels
            convs.append(
                ConvModule(
                    in_channels,
                    self.channels,
                    kernel_size=kernel_size,
                    padding=conv_padding,
                    dilation=dilation,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                )
            )
        self.convs = nn.Sequential(*convs) if convs else nn.Identity()

        if self.concat_input:
            self.conv_cat = ConvModule(
                self.in_channels + self.channels,
                self.channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg,
            )

    def _forward_feature(self, inputs):
        x = self._transform_inputs(inputs)
        feats = self.convs(x)
        if self.concat_input:
            feats = self.conv_cat(torch.cat([x, feats], dim=1))
        return feats

    def forward(self, inputs):
        return self.cls_seg(self._forward_feature(inputs))


def build_fcn_head(in_channels: int, num_classes: int, num_convs: int) -> FCNHead:
    return FCNHead(
        in_channels=in_channels,
        channels=256,
        num_classes=num_classes,
        num_convs=num_convs,
        in_index=-1,
        concat_input=False,
        dropout_ratio=0.1,
        align_corners=False,
    )


# ============================================================
# Optional D8 flow-aware feature refinement
# ============================================================


# Optional D8 feature-refinement experiment. This is separate from the
# flow-relation attention used by the advisory head (paper Sec. 4.4).
class FlowAwareHydrologyRefinement(nn.Module):
    """
    Hydrology-structured refinement over dense water-pixel features.

    The D8 branch propagates source-pixel features to their downstream
    destinations following the ArcGIS Pro D8 convention. Modes:

        "spatial" : generic local spatial refinement only
        "d8"      : D8 hydrological refinement only
        "both"    : spatial + D8 refinement

    Disabled by default in TemporalViTModel; enable with --flow-refinement.
    """

    def __init__(
        self,
        channels: int,
        mode: str = "both",
        dropout: float = 0.1,
        bidirectional_d8: bool = False,
    ):
        super().__init__()
        valid_modes = {"spatial", "d8", "both"}
        if mode not in valid_modes:
            raise ValueError(f"mode must be one of {valid_modes}, got {mode!r}")

        self.mode = mode
        self.bidirectional_d8 = bidirectional_d8

        self.spatial_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            Norm2d(channels),
            nn.GELU(),
        )
        self.d8_message_transform = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            Norm2d(channels),
            nn.GELU(),
        )

        fusion_channels = channels * (3 if mode == "both" else 2)
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_channels, channels, 1, bias=False),
            Norm2d(channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

        # Learned residual gate, initialized near zero so training starts
        # close to the unrefined model.
        self.refinement_gate = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

    @staticmethod
    def _shift_without_wrap(tensor, row_shift: int, col_shift: int):
        """Spatial shift with wrapped boundaries zeroed out."""
        shifted = torch.roll(tensor, shifts=(row_shift, col_shift), dims=(-2, -1))

        if row_shift > 0:
            shifted[..., :row_shift, :] = 0
        elif row_shift < 0:
            shifted[..., row_shift:, :] = 0

        if col_shift > 0:
            shifted[..., :, :col_shift] = 0
        elif col_shift < 0:
            shifted[..., :, col_shift:] = 0

        return shifted

    def _propagate_d8(self, features, d8, water_mask):
        """Aggregate upstream messages at downstream water pixels."""
        transformed = self.d8_message_transform(features)

        water_mask = water_mask.bool()
        d8_rounded = torch.round(d8).long()
        destination_water = water_mask.unsqueeze(1).to(features.dtype)

        message_sum = torch.zeros_like(transformed)
        message_count = torch.zeros(
            (features.shape[0], 1, features.shape[2], features.shape[3]),
            dtype=features.dtype,
            device=features.device,
        )

        for direction_code, (dr, dc) in ARCGIS_D8_OFFSETS.items():
            source_mask = ((d8_rounded == direction_code) & water_mask).unsqueeze(1)
            source_messages = transformed * source_mask.to(transformed.dtype)

            downstream_messages = self._shift_without_wrap(source_messages, dr, dc)
            downstream_counts = self._shift_without_wrap(
                source_mask.to(features.dtype), dr, dc
            )

            message_sum = message_sum + downstream_messages * destination_water
            message_count = message_count + downstream_counts * destination_water

            if self.bidirectional_d8:
                reverse_messages = self._shift_without_wrap(
                    transformed * destination_water, -dr, -dc
                )
                reverse_counts = self._shift_without_wrap(destination_water, -dr, -dc)
                source_mask_float = source_mask.to(features.dtype)

                message_sum = message_sum + reverse_messages * source_mask_float
                message_count = message_count + reverse_counts * source_mask_float

        aggregated = message_sum / message_count.clamp_min(1.0)
        return aggregated * destination_water

    def forward(self, features, d8, water_mask):
        water_mask_float = water_mask.unsqueeze(1).to(features.dtype)
        masked_features = features * water_mask_float

        streams = [features]

        if self.mode in {"spatial", "both"}:
            streams.append(self.spatial_branch(masked_features) * water_mask_float)

        if self.mode in {"d8", "both"}:
            streams.append(self._propagate_d8(masked_features, d8, water_mask))

        fused = self.fusion(torch.cat(streams, dim=1))
        refined = features + torch.sigmoid(self.refinement_gate) * fused

        # Leave non-water features untouched; they are ignored by the loss.
        return refined * water_mask_float + features * (1.0 - water_mask_float)


# ============================================================
# EPA consumption-limit conversion and DFL configuration
# ============================================================


# Paper Sec. 4.4, Eq. (6): convert predicted or observed PFOS ng/g to
# allowable meals/month using the same EPA-derived exposure assumptions.
# The 16-meal cap is a reporting bound, not a separate toxicity threshold.
def pfos_concentration_to_meals_per_month(
    concentration_ng_g: torch.Tensor,
    rfd_mg_per_kg_day: float,
    body_weight_kg: float,
    meal_size_g: float,
    relative_source_contribution: float = 1.0,
    target_hazard_quotient: float = 1.0,
    days_per_month: float = 30.44,
    max_meals_per_month: float = 16.0,
    minimum_concentration_ng_g: float = 1.0e-3,
) -> torch.Tensor:
    """
    EPA non-cancer consumption-limit relation:

        CR_lim (kg/day) = RfD * BW * RSC * THQ / C
        meals/month     = CR_lim * days_per_month / meal_size_kg

    Input concentration is ng/g wet weight (1 ng/g = 0.001 mg/kg), so it is
    divided by 1000 before applying the equation. The result is capped at
    max_meals_per_month, which represents an unrestricted category and keeps
    very small concentrations from producing enormous meal limits.

    Independent of the binary segmentation labels.
    """
    concentration_mg_per_kg = (
        concentration_ng_g.clamp_min(minimum_concentration_ng_g) / 1000.0
    )
    meal_size_kg = meal_size_g / 1000.0

    allowable_kg_per_day = (
        rfd_mg_per_kg_day
        * body_weight_kg
        * relative_source_contribution
        * target_hazard_quotient
        / concentration_mg_per_kg
    )
    meals_per_month = allowable_kg_per_day * days_per_month / meal_size_kg

    return meals_per_month.clamp(min=0.0, max=max_meals_per_month)


@dataclass
# Paper Sec. 4.4 and Eqs. (6)-(8): exposure parameters, asymmetric costs,
# and the weights selecting decision-focused versus concentration training.
class ContinuousDFLConfig:
    # EPA-methodology exposure settings for the fixed consumption rule
    # in Eq. (6); these are configurable for different guidance.
    rfd_mg_per_kg_day: float = 1.0e-7
    body_weight_kg: float = 80.0
    meal_size_g: float = 227.0
    relative_source_contribution: float = 0.80
    target_hazard_quotient: float = 1.0
    days_per_month: float = 30.44

    # Numerical / decision settings.
    max_meals_per_month: float = 16.0
    minimum_concentration_ng_g: float = 1.0e-3
    unsafe_cost: float = 3.0
    overprotective_cost: float = 1.0

    # Evaluation tolerances. These do not alter the training objective; they
    # keep tiny numerical overestimates from counting as materially unsafe.
    unsafe_tolerance_meals: float = 0.0
    meaningful_absolute_tolerance_meals: float = 0.05
    meaningful_relative_tolerance: float = 0.25

    # Multitask weights.
    lambda_concentration: float = 0.0
    lambda_decision: float = 0.20
    huber_delta: float = 0.5

    def validate(self) -> "ContinuousDFLConfig":
        positive = {
            "rfd_mg_per_kg_day": self.rfd_mg_per_kg_day,
            "body_weight_kg": self.body_weight_kg,
            "meal_size_g": self.meal_size_g,
            "days_per_month": self.days_per_month,
            "target_hazard_quotient": self.target_hazard_quotient,
            "max_meals_per_month": self.max_meals_per_month,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if not 0 < self.relative_source_contribution <= 1:
            raise ValueError("relative_source_contribution must be in (0, 1].")
        if self.unsafe_cost <= self.overprotective_cost:
            raise ValueError("unsafe_cost should exceed overprotective_cost.")
        if self.lambda_concentration < 0 or self.lambda_decision < 0:
            raise ValueError("Loss weights must be nonnegative.")
        return self

    def concentration_to_meals(self, concentration_ng_g: torch.Tensor) -> torch.Tensor:
        return pfos_concentration_to_meals_per_month(
            concentration_ng_g=concentration_ng_g,
            rfd_mg_per_kg_day=self.rfd_mg_per_kg_day,
            body_weight_kg=self.body_weight_kg,
            meal_size_g=self.meal_size_g,
            relative_source_contribution=self.relative_source_contribution,
            target_hazard_quotient=self.target_hazard_quotient,
            days_per_month=self.days_per_month,
            max_meals_per_month=self.max_meals_per_month,
            minimum_concentration_ng_g=self.minimum_concentration_ng_g,
        )


# ============================================================
# Losses
# ============================================================


# Paper Sec. 4.3, Eq. (4): pixel-confidence-weighted focal BCE.
# M_i comes from noise_masks.py (Eq. (3)); ignored pixels are not supervised.
# The implementation also applies an alpha class weight to the focal term.
class NoiseWeightedFocalLoss(nn.Module):
    """
    Focal BCE over supervised pixels, weighted by a per-pixel noise raster.

    The noise raster for an image is looked up at:
        <split root>/<noise_mask_subdir>/<image stem>_mask.tif
    """

    # When a patch includes negative labels, replace confidence=1.0
    # with this fixed small weight in the segmentation loss.
    CONFIDENT_NEGATIVE_WEIGHT = 0.0029

    def __init__(
        self,
        noise_mask_subdir: str,
        class_weights: Optional[Sequence[float]] = None,
        gamma: float = 2.0,
        default_alpha: float = 0.25,
    ):
        super().__init__()
        self.noise_mask_subdir = noise_mask_subdir
        self.gamma = gamma
        self.default_alpha = default_alpha
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float)
            if class_weights is not None
            else None,
            persistent=False,
        )

    def noise_mask_path(self, image_path: str) -> Path:
        image_path = Path(image_path)
        split_root = image_path.parents[1]
        name = image_path.name.replace(IMAGE_SUFFIX, MASK_SUFFIX)
        return split_root / self.noise_mask_subdir / name

    def load_noise_mask(self, path: Path) -> torch.Tensor:
        with rasterio.open(path) as src:
            return torch.from_numpy(src.read(1)).float()

    def forward(self, predictions, label_mask, image_paths):
        """
        predictions: [B, 1, H, W] logits for the positive class
        label_mask:  [B, H, W] with 0 / 1 supervision and IGNORE_LABEL elsewhere
        """
        device = predictions.device

        noise_masks = torch.stack(
            [self.load_noise_mask(self.noise_mask_path(p)) for p in image_paths]
        ).to(device)

        # Sec. 4.3: expanded water labels supervise training; non-water
        # pixels (value 2) contribute neither BCE nor the confidence weight.
        valid = label_mask != IGNORE_LABEL
        preds_valid = predictions.squeeze(1)[valid]
        labels_valid = label_mask[valid].float()
        noise_valid = noise_masks[valid]

        if (labels_valid == 0).any():
            noise_valid = torch.where(
                noise_valid == 1.0,
                torch.tensor(self.CONFIDENT_NEGATIVE_WEIGHT, device=device),
                noise_valid,
            )

        bce = F.binary_cross_entropy_with_logits(
            preds_valid, labels_valid, reduction="none"
        )
        # Eq. (4): exp(-BCE) is p_t, the probability of the observed class.
        # Focal modulation must use p_t for both positive and negative labels.
        pt = torch.exp(-bce)

        # Class balancing supplements the confidence mask and focal factor;
        # alpha_t is the weight for the observed class.
        alpha = (
            self.class_weights[1]
            if self.class_weights is not None
            else self.default_alpha
        )
        alpha_t = alpha * labels_valid + (1 - alpha) * (1 - labels_valid)

        focal = alpha_t * (1 - pt) ** self.gamma * bce
        return torch.mean(focal * noise_valid)


# Paper Sec. 4.4, Eqs. (6)-(7): apply the EPA consumption rule to both
# predictions and measurements, then penalize unsafe excess more strongly.
# The Huber component is used only when enabled for the Sec. 5.4 baseline.
class ContinuousMealDecisionFocusedLoss(nn.Module):
    """
    Joint concentration regression and continuous decision-focused loss.

    Predicted and observed concentrations pass through the same EPA
    consumption-limit equation. Over-recommending meals is under-protective
    and is penalized more heavily than under-recommending.
    """

    def __init__(self, config: ContinuousDFLConfig):
        super().__init__()
        self.config = config.validate()

    def forward(self, predicted_log1p, true_concentrations, observation_mask):
        valid = observation_mask.bool()

        if valid.sum() == 0:
            zero = predicted_log1p.sum() * 0.0
            empty = torch.empty(
                0, dtype=predicted_log1p.dtype, device=predicted_log1p.device
            )
            return {
                "concentration_loss": zero,
                "decision_loss": zero,
                "true_meals_per_month": empty,
                "pred_meals_per_month": empty,
            }

        pred_log_concentration = predicted_log1p[valid]
        true_concentration = true_concentrations[valid].clamp_min(0.0)

        # Keep concentration prediction calibrated in log space.
        # Concentration-only ablation (Sec. 5.4): log-PFOS Huber loss.
        # Its coefficient is zero for the decision-focused FOCUS objective.
        concentration_loss = F.huber_loss(
            pred_log_concentration,
            torch.log1p(true_concentration),
            delta=self.config.huber_delta,
            reduction="mean",
        )

        # Eq. (6): both sides use the identical bounded decision rule.
        pred_meals = self.config.concentration_to_meals(
            torch.expm1(pred_log_concentration).clamp_min(0.0)
        )
        true_meals = self.config.concentration_to_meals(true_concentration)

        # Log-meal space keeps errors relative rather than dominated by
        # observations with large allowable meal frequencies.
        # Eq. (7): log-meal error preserves relative differences at low
        # allowable consumption, instead of emphasizing large meal counts.
        decision_error = torch.log1p(pred_meals) - torch.log1p(true_meals)

        # Positive error means predicted meals > safe meals: unsafe.
        decision_loss = (
            self.config.unsafe_cost * F.relu(decision_error).pow(2)
            + self.config.overprotective_cost * F.relu(-decision_error).pow(2)
        ).mean()

        return {
            "concentration_loss": concentration_loss,
            "decision_loss": decision_loss,
            "true_meals_per_month": true_meals,
            "pred_meals_per_month": pred_meals,
        }


# ============================================================
# Advisory head
# ============================================================


# Paper Sec. 4.4, Algorithm 1: condition the sampled-pixel prediction on
# fish species and hydrologically connected context from the D8 network.
class LocalHydrologicAttentionConcentrationHead(nn.Module):
    """
    Predict PFOS concentration from:
      1) the local feature at the sampled fish pixel,
      2) an attention-weighted summary of contextual pixels, and
      3) a learned fish-species embedding.

    Upstream/downstream relation and D8 network distance enter as additive
    biases on the attention logits:

        score_ij = q_i^T k_j / sqrt(d) + b_relation(i,j) + b_step(i,j)

    This shapes which contextual pixels receive attention without altering
    their semantic feature vectors.

    context_mode:
        "local"      : sampled-pixel feature only
        "euclidean"  : generic nearby-water context
        "hydrologic" : D8-connected context with relative attention bias
    """

    # Relation IDs: 0 = padding / non-hydrologic, 1 = upstream, 2 = downstream.
    NUM_FLOW_RELATIONS = 3

    def __init__(
        self,
        feature_dim: int,
        num_species: int,
        species_embed_dim: int = 32,
        hidden_dim: int = 256,
        attention_dim: int = 128,
        dropout: float = 0.20,
        context_mode: str = "hydrologic",
        max_hydrologic_steps: int = 32,
    ):
        super().__init__()
        valid_modes = {"local", "euclidean", "hydrologic"}
        if context_mode not in valid_modes:
            raise ValueError(
                f"context_mode must be one of {valid_modes}, got {context_mode!r}."
            )
        if num_species < 1:
            raise ValueError("num_species must be >= 1.")
        if max_hydrologic_steps < 1:
            raise ValueError("max_hydrologic_steps must be >= 1.")

        self.context_mode = context_mode
        self.feature_dim = feature_dim
        self.attention_dim = attention_dim
        self.max_hydrologic_steps = int(max_hydrologic_steps)

        self.species_embedding = nn.Embedding(
            num_species, species_embed_dim, padding_idx=0
        )

        self.flow_relation_bias = nn.Embedding(self.NUM_FLOW_RELATIONS, 1, padding_idx=0)
        # Step 0 is padding; real D8 graph distances start at 1.
        self.network_step_bias = nn.Embedding(
            self.max_hydrologic_steps + 1, 1, padding_idx=0
        )
        # Zero-initialized so training starts from content-only attention.
        nn.init.zeros_(self.flow_relation_bias.weight)
        nn.init.zeros_(self.network_step_bias.weight)

        self.query_projection = nn.Linear(feature_dim, attention_dim, bias=False)
        self.key_projection = nn.Linear(feature_dim, attention_dim, bias=False)
        self.value_projection = nn.Linear(feature_dim, feature_dim, bias=False)

        self.context_gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 1),
        )
        self.context_output = nn.Linear(feature_dim, feature_dim, bias=False)
        self.fused_norm = nn.LayerNorm(feature_dim)

        self.regressor = nn.Sequential(
            nn.Linear(feature_dim + species_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    @staticmethod
    def _sample_dense_features(dense_features, rows, cols):
        """dense_features [B,C,H,W]; rows/cols [B,...] -> [B,...,C]."""
        batch_size, _, height, width = dense_features.shape

        rows = rows.long().clamp(0, height - 1)
        cols = cols.long().clamp(0, width - 1)

        feature_grid = dense_features.permute(0, 2, 3, 1).contiguous()
        view_shape = [batch_size] + [1] * (rows.ndim - 1)
        batch_index = (
            torch.arange(batch_size, device=dense_features.device)
            .view(*view_shape)
            .expand_as(rows)
        )
        return feature_grid[batch_index, rows, cols]

    # Algorithm 1, step 2: relation (up/downstream) and network-step
    # embeddings add learned offsets to attention logits.
    def _build_attention_bias(
        self, context_flow_relation, context_network_steps, context_mask
    ):
        """Additive attention-logit bias of shape [B,M,K]."""
        relation_ids = context_flow_relation.long().clamp(0, self.NUM_FLOW_RELATIONS - 1)
        step_ids = context_network_steps.long().clamp(0, self.max_hydrologic_steps)

        bias = self.flow_relation_bias(relation_ids).squeeze(-1) + self.network_step_bias(
            step_ids
        ).squeeze(-1)

        # Padded entries contribute no learned positional bias.
        return bias * context_mask.to(bias.dtype)

    # Algorithm 1, steps 1 and 3-4: query the sampled pixel, mask padded
    # neighbors, and take the weighted sum of connected context features.
    def _attend_to_context(
        self, local_features, context_features, context_mask, attention_bias=None
    ):
        """local [B,M,C]; context [B,M,K,C]; mask/bias [B,M,K]."""
        query = self.query_projection(local_features).unsqueeze(-2)
        keys = self.key_projection(context_features)
        values = self.value_projection(context_features)

        scores = (query * keys).sum(dim=-1) / (self.attention_dim ** 0.5)
        if attention_bias is not None:
            scores = scores + attention_bias.to(scores.dtype)

        mask_float = context_mask.to(scores.dtype)
        scores = scores.masked_fill(~context_mask.bool(), -1.0e4)

        attention = torch.softmax(scores, dim=-1) * mask_float
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)

        context_summary = (attention.unsqueeze(-1) * values).sum(dim=-2)
        return context_summary, attention

    def forward(
        self,
        dense_features,
        rows,
        cols,
        species_ids,
        context_rows=None,
        context_cols=None,
        context_mask=None,
        context_flow_relation=None,
        context_network_steps=None,
    ):
        """dense_features [B,C,H,W]; rows/cols/species_ids [B,M]; context [B,M,K]."""
        local_features = self._sample_dense_features(dense_features, rows, cols)

        context_summary = torch.zeros_like(local_features)
        attention = None
        gate = torch.zeros(
            *local_features.shape[:-1],
            1,
            dtype=local_features.dtype,
            device=local_features.device,
        )

        use_context = (
            self.context_mode != "local"
            and context_rows is not None
            and context_cols is not None
            and context_mask is not None
        )

        if use_context:
            context_features = self._sample_dense_features(
                dense_features, context_rows, context_cols
            )

            attention_bias = None
            if self.context_mode == "hydrologic":
                if context_flow_relation is None or context_network_steps is None:
                    raise ValueError(
                        "Hydrologic context requires context_flow_relation "
                        "and context_network_steps."
                    )
                attention_bias = self._build_attention_bias(
                    context_flow_relation, context_network_steps, context_mask
                )

            context_summary, attention = self._attend_to_context(
                local_features, context_features, context_mask, attention_bias
            )
            # Appendix O: gate the hydrologic summary before adding it to
            # the sampled-pixel representation used by the regressor.
            gate = torch.sigmoid(
                self.context_gate(
                    torch.cat([local_features, context_summary], dim=-1)
                )
            )

        fused_features = self.fused_norm(
            local_features + gate * self.context_output(context_summary)
        )
        species_features = self.species_embedding(species_ids.long())

        raw = self.regressor(
            torch.cat([fused_features, species_features], dim=-1)
        ).squeeze(-1)

        # Positive log1p concentration maps back to nonnegative PFOS ng/g;
        # the EPA decision rule is applied in the loss (Algorithm 1, step 6).
        predicted_log1p = F.softplus(raw)

        return {
            "pred_log1p_concentration": predicted_log1p,
            "pred_concentration_ng_g": torch.expm1(predicted_log1p),
            "context_attention": attention,
            "context_gate": gate.squeeze(-1),
        }


# ============================================================
# Full model
# ============================================================


# Paper Fig. 2 and Eq. (8): shared pretrained encoder, two segmentation
# decoders, and a fish-advisory head trained under one combined objective.
class TemporalViTModel(nn.Module):
    """Shared encoder with the FOCUS segmentation pathway plus the DFL branch."""

    def __init__(
        self,
        num_classes: int,
        num_species: int,
        img_size: int = 256,
        patch_size: int = 16,
        num_frames: int = 1,
        in_chans: int = 29,
        embed_dim: int = 768,
        output_embed_dim: int = 768,
        pretrained: Optional[str] = None,
        species_embed_dim: int = 32,
        advisory_hidden_dim: int = 256,
        advisory_attention_dim: int = 128,
        advisory_context_mode: str = "hydrologic",
        flow_refinement_mode: Optional[str] = None,
    ):
        super().__init__()
        self.advisory_context_mode = advisory_context_mode

        self.encoder = TemporalViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            num_frames=num_frames,
            in_chans=in_chans,
            embed_dim=embed_dim,
            pretrained=pretrained,
        )
        self.neck = ConvTransformerTokensToEmbeddingNeck(
            embed_dim=embed_dim,
            output_embed_dim=output_embed_dim,
            Hp=img_size // patch_size,
            Wp=img_size // patch_size,
            drop_cls_token=True,
        )

        self.flow_refinement = (
            FlowAwareHydrologyRefinement(output_embed_dim, mode=flow_refinement_mode)
            if flow_refinement_mode
            else None
        )

        # Original FOCUS segmentation pathway, intentionally unchanged.
        self.head = build_fcn_head(output_embed_dim, num_classes, num_convs=1)
        self.head2 = build_fcn_head(output_embed_dim, num_classes, num_convs=2)

        self.advisory_head = LocalHydrologicAttentionConcentrationHead(
            feature_dim=output_embed_dim,
            num_species=num_species,
            species_embed_dim=species_embed_dim,
            hidden_dim=advisory_hidden_dim,
            attention_dim=advisory_attention_dim,
            context_mode=advisory_context_mode,
        )

    def forward(
        self,
        x,
        observation_rows=None,
        observation_cols=None,
        species_ids=None,
        context_rows=None,
        context_cols=None,
        context_mask=None,
        context_flow_relation=None,
        context_network_steps=None,
        d8=None,
        water_mask=None,
    ):
        dense_features = self.neck(self.encoder(x))[0]

        if self.flow_refinement is not None:
            if d8 is None or water_mask is None:
                raise ValueError("Flow refinement requires d8 and water_mask.")
            dense_features = self.flow_refinement(dense_features, d8, water_mask)

        feature_tuple = (dense_features,)
        outputs = {
            "logits": self.head(feature_tuple),
            "aux_logits": self.head2(feature_tuple),
            "dense_features": dense_features,
            "pred_log1p_concentration": None,
            "pred_concentration_ng_g": None,
            "context_attention": None,
            "context_gate": None,
        }

        if (
            observation_rows is not None
            and observation_cols is not None
            and species_ids is not None
        ):
            outputs.update(
                self.advisory_head(
                    dense_features=dense_features,
                    rows=observation_rows,
                    cols=observation_cols,
                    species_ids=species_ids,
                    context_rows=context_rows,
                    context_cols=context_cols,
                    context_mask=context_mask,
                    context_flow_relation=context_flow_relation,
                    context_network_steps=context_network_steps,
                )
            )

        return outputs


# ============================================================
# Dataset
# ============================================================


def preprocess_image(image: np.ndarray, means: np.ndarray, stds: np.ndarray):
    """Normalize per band and add the singleton temporal axis: (C, 1, H, W)."""
    means = np.asarray(means, dtype=np.float32).reshape(-1, 1, 1)
    stds = np.asarray(stds, dtype=np.float32).reshape(-1, 1, 1)
    normalized = (image - means) / stds
    return torch.from_numpy(
        normalized.reshape(normalized.shape[0], 1, *normalized.shape[-2:])
    ).to(torch.float32)


def make_species_vocabulary(
    training_csv: str, species_column: str = "species"
) -> Dict[str, int]:
    """Species vocabulary from training data only; ID 0 is unseen/padding."""
    dataframe = pd.read_csv(training_csv)
    if species_column not in dataframe.columns:
        raise ValueError(f"{training_csv} does not contain {species_column!r}.")

    species = sorted({str(v).strip() for v in dataframe[species_column].dropna()})
    mapping = {"<UNK>": 0}
    mapping.update({name: index + 1 for index, name in enumerate(species)})
    return mapping


# Paper Secs. 4.1, 4.3-4.4: retain expanded masks for segmentation training
# but use sparse measured locations for fish-advisory supervision.
class MultibandTiffAdvisoryDataset(Dataset):
    """
    Multiband rasters plus per-patch fish observations.

    Each item carries the dense segmentation mask, the sparse mask, the raw D8
    band, a water mask, and padded arrays of fish observations with their
    hydrologic context coordinates.
    """

    def __init__(
        self,
        image_dir: Path,
        label_dir: Path,
        sparse_label_dir: Path,
        bands: Sequence[int],
        data_mean: Sequence[float],
        data_std: Sequence[float],
        advisory_csv: str,
        species_to_id: Dict[str, int],
        image_column: str = "image_name",
        species_column: str = "species",
        concentration_column: str = "pfos_ng_g",
        context_mode: str = "hydrologic",
        max_context_points: int = 64,
        max_upstream_steps: int = 8,
        max_downstream_steps: int = 0,
        euclidean_radius: int = 5,
    ):
        valid_context_modes = {"local", "euclidean", "hydrologic"}
        if context_mode not in valid_context_modes:
            raise ValueError(
                f"context_mode must be one of {valid_context_modes}, "
                f"got {context_mode!r}."
            )
        if max_context_points < 1:
            raise ValueError("max_context_points must be >= 1.")
        if max_upstream_steps < 0 or max_downstream_steps < 0:
            raise ValueError("Step budgets must be >= 0.")
        if euclidean_radius < 1:
            raise ValueError("euclidean_radius must be >= 1.")

        self.context_mode = context_mode
        self.max_context_points = int(max_context_points)
        self.max_upstream_steps = int(max_upstream_steps)
        self.max_downstream_steps = int(max_downstream_steps)
        self.euclidean_radius = int(euclidean_radius)

        self.bands = list(bands)
        self.data_mean = np.asarray(data_mean, dtype=np.float32)
        self.data_std = np.asarray(data_std, dtype=np.float32)
        self.species_to_id = species_to_id

        self.image_paths: List[str] = []
        self.label_paths: List[str] = []
        self.sparse_label_paths: List[str] = []

        for image_file in sorted(glob.glob(os.path.join(str(image_dir), "*.tif"))):
            mask_name = os.path.basename(image_file).replace(IMAGE_SUFFIX, MASK_SUFFIX)
            label_file = os.path.join(str(label_dir), mask_name)
            sparse_file = os.path.join(str(sparse_label_dir), mask_name)

            if os.path.exists(label_file) and os.path.exists(sparse_file):
                self.image_paths.append(image_file)
                self.label_paths.append(label_file)
                self.sparse_label_paths.append(sparse_file)

        self.observations_by_image = self._load_observations(
            advisory_csv, image_column, species_column, concentration_column
        )

        self.max_observations = max(
            [
                len(self.observations_by_image.get(os.path.basename(path), []))
                for path in self.image_paths
            ]
            + [1]
        )

        logger.info(
            "Dataset %s: patches=%d, max fish records/patch=%d",
            image_dir,
            len(self.image_paths),
            self.max_observations,
        )

    def _load_observations(
        self,
        advisory_csv: str,
        image_column: str,
        species_column: str,
        concentration_column: str,
    ) -> Dict[str, List[Dict[str, float]]]:
        advisory_df = pd.read_csv(advisory_csv)

        required = {image_column, species_column, concentration_column}
        missing = required - set(advisory_df.columns)
        if missing:
            raise ValueError(f"Advisory CSV is missing columns: {sorted(missing)}")

        advisory_df = advisory_df.copy()
        advisory_df[image_column] = (
            advisory_df[image_column].astype(str).map(os.path.basename)
        )
        advisory_df[concentration_column] = pd.to_numeric(
            advisory_df[concentration_column], errors="coerce"
        )
        advisory_df = advisory_df.dropna(
            subset=[image_column, species_column, concentration_column]
        )
        advisory_df = advisory_df[advisory_df[concentration_column] >= 0]

        observations: Dict[str, List[Dict[str, float]]] = {}
        for image_name, group in advisory_df.groupby(image_column):
            observations[os.path.basename(image_name)] = [
                {
                    "species_id": self.species_to_id.get(
                        str(row[species_column]).strip(), 0
                    ),
                    "concentration": float(row[concentration_column]),
                }
                for _, row in group.iterrows()
            ]
        return observations

    def __len__(self) -> int:
        return len(self.image_paths)

    # -- context construction -------------------------------------------------

    @staticmethod
    def _in_bounds(row: int, col: int, height: int, width: int) -> bool:
        return 0 <= row < height and 0 <= col < width

    @staticmethod
    def _extract_sparse_observation_location(
        sparse_mask: np.ndarray, water_mask: np.ndarray
    ) -> Optional[Tuple[int, int]]:
        """
        Observed sparse pixel nearest the patch center.

        The sparse label value itself (0 or 1) is ignored; the mask only
        identifies actual fish-sampling locations.
        """
        valid_locations = np.argwhere((sparse_mask != IGNORE_LABEL) & water_mask)
        if len(valid_locations) == 0:
            return None

        height, width = sparse_mask.shape
        center = np.array([(height - 1) / 2.0, (width - 1) / 2.0])
        nearest = np.argmin(np.sum((valid_locations - center) ** 2, axis=1))
        row, col = valid_locations[nearest]
        return int(row), int(col)

    def _build_euclidean_context(self, sample_row, sample_col, water_mask):
        height, width = water_mask.shape
        radius = self.euclidean_radius
        candidates = []

        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if dr == 0 and dc == 0:
                    continue
                distance_squared = dr * dr + dc * dc
                if distance_squared > radius ** 2:
                    continue

                row, col = sample_row + dr, sample_col + dc
                if self._in_bounds(row, col, height, width) and water_mask[row, col]:
                    candidates.append((distance_squared, row, col))

        candidates.sort(key=lambda item: item[0])
        return [
            (row, col, 0, 0)
            for _, row, col in candidates[: self.max_context_points]
        ]

    def _upstream_neighbors(self, row, col, d8, water_mask):
        """Water pixels whose D8 direction points into (row, col)."""
        height, width = d8.shape
        upstream = []

        for code, (dr, dc) in ARCGIS_D8_OFFSETS.items():
            candidate_row, candidate_col = row - dr, col - dc
            if not self._in_bounds(candidate_row, candidate_col, height, width):
                continue
            if not water_mask[candidate_row, candidate_col]:
                continue
            if int(round(float(d8[candidate_row, candidate_col]))) == code:
                upstream.append((candidate_row, candidate_col))

        return upstream

    # Paper Sec. 4.4, Algorithm 1: traverse D8 connections from the sampled
    # pixel and record upstream/downstream relation plus graph-step distance.
    # These discrete attributes become the attention biases, not distances
    # through land or straight-line Euclidean offsets.
    def _build_hydrologic_context(self, sample_row, sample_col, d8, water_mask):
        """Return (row, col, relation_id, network_step); 1 = upstream, 2 = downstream."""
        height, width = d8.shape
        center = (sample_row, sample_col)
        visited = {center}
        ordered_context: List[Tuple[int, int, int, int]] = []
        frontier = [center]

        for step in range(1, self.max_upstream_steps + 1):
            next_frontier = []
            for row, col in frontier:
                for neighbor in self._upstream_neighbors(row, col, d8, water_mask):
                    if neighbor in visited:
                        continue
                    visited.add(neighbor)
                    ordered_context.append((neighbor[0], neighbor[1], 1, step))
                    next_frontier.append(neighbor)
                    if len(ordered_context) >= self.max_context_points:
                        return ordered_context
            if not next_frontier:
                break
            frontier = next_frontier

        row, col = center
        for step in range(1, self.max_downstream_steps + 1):
            code = int(round(float(d8[row, col])))
            if code not in ARCGIS_D8_OFFSETS:
                break

            dr, dc = ARCGIS_D8_OFFSETS[code]
            next_row, next_col = row + dr, col + dc
            if not self._in_bounds(next_row, next_col, height, width):
                break
            if not water_mask[next_row, next_col]:
                break

            if (next_row, next_col) not in visited:
                visited.add((next_row, next_col))
                ordered_context.append((next_row, next_col, 2, step))
                if len(ordered_context) >= self.max_context_points:
                    break

            row, col = next_row, next_col

        return ordered_context

    def _build_context(self, sample_row, sample_col, d8, water_mask):
        if self.context_mode == "local":
            return []
        if self.context_mode == "euclidean":
            return self._build_euclidean_context(sample_row, sample_col, water_mask)
        return self._build_hydrologic_context(sample_row, sample_col, d8, water_mask)

    # -- item assembly --------------------------------------------------------

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]

        with rasterio.open(image_path) as src:
            img = np.stack([src.read(band) for band in self.bands], axis=0).astype(
                np.float32
            )

        raw_d8 = img[D8_BAND_INDEX].copy()  # keep pre-normalization D8 codes

        with rasterio.open(self.label_paths[idx]) as src:
            label = src.read(1)
        with rasterio.open(self.sparse_label_paths[idx]) as src:
            sparse_label = src.read(1)

        water_mask = np.isin(label, [0, 1])

        n_obs, n_ctx = self.max_observations, self.max_context_points
        obs_rows = np.zeros(n_obs, dtype=np.int64)
        obs_cols = np.zeros(n_obs, dtype=np.int64)
        species_ids = np.zeros(n_obs, dtype=np.int64)
        concentrations = np.zeros(n_obs, dtype=np.float32)
        observation_mask = np.zeros(n_obs, dtype=bool)
        context_rows = np.zeros((n_obs, n_ctx), dtype=np.int64)
        context_cols = np.zeros((n_obs, n_ctx), dtype=np.int64)
        context_mask = np.zeros((n_obs, n_ctx), dtype=bool)
        context_flow_relation = np.zeros((n_obs, n_ctx), dtype=np.int64)
        context_network_steps = np.zeros((n_obs, n_ctx), dtype=np.int64)

        # Sec. 4.3 and Sec. 5.5: advisory labels refer to observed fish sites;
        # dense expanded segmentation labels do not define a fish sample.
        location = self._extract_sparse_observation_location(sparse_label, water_mask)
        observations = self.observations_by_image.get(os.path.basename(image_path), [])

        # Every fish record for this patch uses the sampled pixel encoded by
        # the sparse mask, so several species may share one location.
        if location is not None and observations:
            sample_row, sample_col = location
            context = self._build_context(sample_row, sample_col, raw_d8, water_mask)[
                :n_ctx
            ]
            count = len(context)

            if count:
                context_values = np.asarray(context, dtype=np.int64)

            for i, observation in enumerate(observations[:n_obs]):
                obs_rows[i] = sample_row
                obs_cols[i] = sample_col
                species_ids[i] = observation["species_id"]
                concentrations[i] = observation["concentration"]
                observation_mask[i] = True

                if count:
                    context_rows[i, :count] = context_values[:, 0]
                    context_cols[i, :count] = context_values[:, 1]
                    context_flow_relation[i, :count] = context_values[:, 2]
                    context_network_steps[i, :count] = context_values[:, 3]
                    context_mask[i, :count] = True

        return {
            "images": preprocess_image(img, self.data_mean, self.data_std),
            "labels": torch.from_numpy(label.astype(np.int64)),
            "labels_sparse": torch.from_numpy(sparse_label.astype(np.int64)),
            "d8": torch.from_numpy(raw_d8),
            "water_mask": torch.from_numpy(water_mask),
            "observation_rows": torch.from_numpy(obs_rows),
            "observation_cols": torch.from_numpy(obs_cols),
            "species_ids": torch.from_numpy(species_ids),
            "concentrations_ng_g": torch.from_numpy(concentrations),
            "observation_mask": torch.from_numpy(observation_mask),
            "context_rows": torch.from_numpy(context_rows),
            "context_cols": torch.from_numpy(context_cols),
            "context_mask": torch.from_numpy(context_mask),
            "context_flow_relation": torch.from_numpy(context_flow_relation),
            "context_network_steps": torch.from_numpy(context_network_steps),
            "image_paths": image_path,
        }


# ============================================================
# Batch plumbing
# ============================================================

ADVISORY_KEYS = (
    "observation_rows",
    "observation_cols",
    "species_ids",
    "context_rows",
    "context_cols",
    "context_mask",
    "context_flow_relation",
    "context_network_steps",
)


def advisory_inputs(batch, device, include_flow: bool = False):
    inputs = {key: batch[key].to(device) for key in ADVISORY_KEYS}
    if include_flow:
        inputs["d8"] = batch["d8"].to(device)
        inputs["water_mask"] = batch["water_mask"].to(device)
    return inputs


# ============================================================
# Training
# ============================================================


def train(
    model: nn.Module,
    train_loader: DataLoader,
    segmentation_criterion: nn.Module,
    advisory_criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    dfl_config: ContinuousDFLConfig,
    device: torch.device,
    num_epochs: int,
    output_dir: Path,
    run_name: str,
    ema_decay: float = 0.999,
    grad_clip: float = 5.0,
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    use_flow = model.flow_refinement is not None

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for epoch in range(num_epochs):
        model.train()
        running = {"total": 0.0, "seg": 0.0, "conc": 0.0, "dfl": 0.0}
        observed_count = 0

        for batch in train_loader:
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)
            concentrations = batch["concentrations_ng_g"].to(device)
            observation_mask = batch["observation_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                images, **advisory_inputs(batch, device, include_flow=use_flow)
            )

            # Eq. (4): apply the same confidence-weighted focal loss to
            # the main and auxiliary segmentation decoders.
            segmentation_loss = segmentation_criterion(
                outputs["logits"], labels, batch["image_paths"]
            ) + segmentation_criterion(
                outputs["aux_logits"], labels, batch["image_paths"]
            )

            advisory_losses = advisory_criterion(
                predicted_log1p=outputs["pred_log1p_concentration"],
                true_concentrations=concentrations,
                observation_mask=observation_mask,
            )
            concentration_loss = advisory_losses["concentration_loss"]
            decision_loss = advisory_losses["decision_loss"]

            # Eq. (8): joint gradient update through the shared encoder.
            # The concentration term is active only in the Huber ablation.
            total_loss = (
                segmentation_loss
                + dfl_config.lambda_concentration * concentration_loss
                + dfl_config.lambda_decision * decision_loss
            )
            if not torch.isfinite(total_loss):
                raise RuntimeError("Non-finite total loss encountered.")

            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            scheduler.step()

            running["total"] += float(total_loss.item())
            running["seg"] += float(segmentation_loss.item())
            running["conc"] += float(concentration_loss.item())
            running["dfl"] += float(decision_loss.item())
            observed_count += int(observation_mask.sum().item())

            with torch.no_grad():
                for key, value in model.state_dict().items():
                    if torch.is_floating_point(value):
                        ema_state[key].mul_(ema_decay).add_(
                            value.detach(), alpha=1.0 - ema_decay
                        )
                    else:
                        ema_state[key] = value.detach().clone()

        n = max(1, len(train_loader))
        logger.info(
            "Epoch [%d/%d] total=%.5f seg=%.5f conc_raw=%.5f conc_weighted=%.5f "
            "dfl_raw=%.5f dfl_weighted=%.5f observations=%d",
            epoch + 1,
            num_epochs,
            running["total"] / n,
            running["seg"] / n,
            running["conc"] / n,
            dfl_config.lambda_concentration * running["conc"] / n,
            running["dfl"] / n,
            dfl_config.lambda_decision * running["dfl"] / n,
            observed_count,
        )

    model_path = output_dir / f"{run_name}.pth"
    ema_path = output_dir / f"{run_name}_ema.pth"
    torch.save(model.state_dict(), model_path)
    torch.save(ema_state, ema_path)
    logger.info("Saved %s and %s", model_path, ema_path)

    return model_path, ema_path


# ============================================================
# Evaluation
# ============================================================


@torch.no_grad()
# Paper Sec. 5.5: report segmentation metrics at directly measured held-out
# sites (sparse mask), not over the expanded training pseudo-labels.
def evaluate_segmentation_branch(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    threshold: float = 0.75,
    label_key: str = "labels_sparse",
):
    """Threshold the positive-class logits and score against the chosen mask."""
    model.eval()
    use_flow = model.flow_refinement is not None

    all_preds, all_labels = [], []
    for batch in data_loader:
        images = batch["images"].to(device)
        labels = batch[label_key].to(device)

        outputs = model(
            images, **advisory_inputs(batch, device, include_flow=use_flow)
        )
        probs = torch.sigmoid(outputs["logits"])
        preds = (probs > threshold).long().squeeze(1)

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    return evaluate_segmentation(
        torch.cat(all_preds, dim=0), torch.cat(all_labels, dim=0)
    )


@torch.no_grad()
# Paper Secs. 5.5-6.2: assess meals/month error, unsafe excess, and the
# asymmetric cost from Eq. (7) after the common EPA rule (Eq. (6)).
def evaluate_decision_branch(
    model: nn.Module,
    data_loader: DataLoader,
    dfl_config: ContinuousDFLConfig,
    device: torch.device,
    nondetect_value_ng_g: Optional[float] = None,
    nondetect_atol: float = 1e-6,
    export_predictions_csv: Optional[Path] = None,
):
    """
    Concentration and meal-recommendation metrics.

    If nondetect_value_ng_g is given (the year's MDL/sqrt(2) substitution),
    those records are dropped before any metric is computed.
    """
    model.eval()
    use_flow = model.flow_refinement is not None

    true_concentration_chunks, pred_concentration_chunks = [], []
    prediction_records = []

    for batch in data_loader:
        images = batch["images"].to(device)
        concentrations = batch["concentrations_ng_g"].to(device)
        observation_mask = batch["observation_mask"].to(device)

        outputs = model(
            images, **advisory_inputs(batch, device, include_flow=use_flow)
        )

        valid = observation_mask.bool()
        if valid.sum() == 0:
            continue

        true_concentration_chunks.append(concentrations[valid].clamp_min(0.0).cpu())
        pred_concentration_chunks.append(
            outputs["pred_concentration_ng_g"][valid].clamp_min(0.0).cpu()
        )
        if export_predictions_csv is not None:
            for image_idx, fish_idx in valid.nonzero(as_tuple=False).tolist():
                prediction_records.append({
                    "image_name": os.path.basename(batch["image_paths"][image_idx]),
                    "species_id": int(batch["species_ids"][image_idx, fish_idx]),
                    "observation_row": int(batch["observation_rows"][image_idx, fish_idx]),
                    "observation_col": int(batch["observation_cols"][image_idx, fish_idx]),
                })

    if not true_concentration_chunks:
        raise RuntimeError("No valid fish observations were found in evaluation.")

    true_concentration = torch.cat(true_concentration_chunks)
    pred_concentration = torch.cat(pred_concentration_chunks)

    if nondetect_value_ng_g is not None:
        detected = ~np.isclose(
            true_concentration.numpy(),
            nondetect_value_ng_g,
            rtol=0.0,
            atol=nondetect_atol,
        )
        if detected.sum() == 0:
            raise RuntimeError("No detected observations remain after filtering.")
        if export_predictions_csv is not None:
            prediction_records = [
                record for record, keep in zip(prediction_records, detected) if keep
            ]
        detected = torch.from_numpy(detected)
        true_concentration = true_concentration[detected]
        pred_concentration = pred_concentration[detected]

    true_meals = dfl_config.concentration_to_meals(true_concentration).numpy()
    pred_meals = dfl_config.concentration_to_meals(pred_concentration).numpy()
    true_concentration = true_concentration.numpy()
    pred_concentration = pred_concentration.numpy()

    # Concentration accuracy and bias.
    concentration_error = pred_concentration - true_concentration
    concentration_mae = float(np.mean(np.abs(concentration_error)))
    concentration_log_rmse = float(
        np.sqrt(
            np.mean((np.log1p(pred_concentration) - np.log1p(true_concentration)) ** 2)
        )
    )

    # Eq. (7) and Sec. 5.5: positive meal error is unsafe over-recommendation;
    # the negative side is a conservative shortfall.
    # Directional meal-recommendation metrics.
    meal_error = pred_meals - true_meals
    unsafe_zero = meal_error > dfl_config.unsafe_tolerance_meals
    conservative_zero = meal_error < -dfl_config.unsafe_tolerance_meals
    unsafe_absolute = meal_error > dfl_config.meaningful_absolute_tolerance_meals
    unsafe_relative = pred_meals > (
        true_meals * (1.0 + dfl_config.meaningful_relative_tolerance) + 1.0e-8
    )

    unsafe_excess = np.maximum(meal_error, 0.0)
    conservative_shortfall = np.maximum(-meal_error, 0.0)

    log_error = np.log1p(pred_meals) - np.log1p(true_meals)
    asymmetric_decision_cost = float(
        np.mean(
            dfl_config.unsafe_cost * np.maximum(log_error, 0.0) ** 2
            + dfl_config.overprotective_cost * np.maximum(-log_error, 0.0) ** 2
        )
    )

    if export_predictions_csv is not None:
        csv_path = Path(export_predictions_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if len(prediction_records) != len(true_concentration):
            raise RuntimeError("CSV identifiers and valid observations are misaligned.")
        table = pd.DataFrame(prediction_records)
        table["true_pfos_ng_g"] = true_concentration
        table["pred_pfos_ng_g"] = pred_concentration
        table["true_meals_per_month"] = true_meals
        table["pred_meals_per_month"] = pred_meals
        table["meal_error"] = meal_error
        table["unsafe_excess_meals_per_month"] = unsafe_excess
        table.to_csv(csv_path, index=False)
        logger.info("Wrote %d fish observations to %s", len(table), csv_path)

    return {
        "concentration_mae_ng_g": concentration_mae,
        "concentration_log_rmse": concentration_log_rmse,
        "mean_concentration_bias_ng_g": float(np.mean(concentration_error)),
        "median_concentration_bias_ng_g": float(np.median(concentration_error)),
        "concentration_underprediction_rate": float(np.mean(concentration_error < 0.0)),
        "meals_per_month_mae": float(np.mean(np.abs(meal_error))),
        "meals_per_month_log_rmse": float(np.sqrt(np.mean(log_error ** 2))),
        "unsafe_overrecommendation_rate_zero_tolerance": float(np.mean(unsafe_zero)),
        "unsafe_overrecommendation_rate_absolute_tolerance": float(
            np.mean(unsafe_absolute)
        ),
        "unsafe_overrecommendation_rate_relative_tolerance": float(
            np.mean(unsafe_relative)
        ),
        "conservative_underrecommendation_rate_zero_tolerance": float(
            np.mean(conservative_zero)
        ),
        "mean_unsafe_excess_meals_per_month": float(np.mean(unsafe_excess)),
        "mean_unsafe_excess_when_unsafe": float(
            np.mean(unsafe_excess[unsafe_zero]) if unsafe_zero.any() else 0.0
        ),
        "median_unsafe_excess_when_unsafe": float(
            np.median(unsafe_excess[unsafe_zero]) if unsafe_zero.any() else 0.0
        ),
        "mean_conservative_shortfall_meals_per_month": float(
            np.mean(conservative_shortfall)
        ),
        "mean_asymmetric_decision_cost": asymmetric_decision_cost,
        "n_fish_observations": int(len(true_concentration)),
    }


# ============================================================
# Normalization statistics
# ============================================================
# Per-band means and standard deviations for the 29-band stack, in band order.
# Recompute these if the band list or the source imagery changes.

DATA_MEAN = [
    45.23007249462512, 1718.7826882909746, 626.1653401163896, 1796.5531525112108,
    1056.6843752784466, 999.9333260395497, 874.4826496450255, 142.3602005152697,
    837.4942324012211, 335.1167582530091, 2637.9360886344293, 1176.3839465103213,
    278.90566351541537, 8108.406468854762, 1649.7192296234693, 461.22162680012406,
    2090.1036678427267, 3375.1542453977486, 3624.83975617666, 10829.480369949819,
    4632.126263565103, 6299.545176127673, 2700.0554100080694, 4571.426798709467,
    4597.458755670318, 9764.242805730326, 19612.598879362024, 49923.88982366572,
    28.865563799244487,
]

DATA_STD = [
    27.140283181171245, 1805.508763557568, 930.7377757345234, 2241.626743335355,
    923.6589688270174, 712.6394710126107, 1036.7548725743043, 163.158854310443,
    790.3505137086802, 312.48302325563077, 2311.1860366304068, 1241.4713612670907,
    304.6552274833393, 4302.241373447229, 1987.2874225857793, 599.9356674324432,
    2353.623768385824, 2029.1448499112264, 3544.488027841077, 8545.136609783907,
    4837.101789770196, 6930.545137737337, 2496.7854541502447, 4267.834079737915,
    5085.634691148572, 6067.199494491615, 18517.89815436383, 21254.65514497587,
    39.73357777641705,
]

BANDS = list(range(1, 30))  # rasterio band indices are 1-based


def load_raster_normalization(path: Optional[Path] = None):
    """Read per-year band selection and train-split normalization values.

    The built-in 29-band values are for 2008. Always supply a year-specific
    file for the 33-band (2019) and 41-band (2022) datasets.
    """
    if path is None:
        return list(BANDS), list(DATA_MEAN), list(DATA_STD)

    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    bands = [int(v) for v in config["bands"]]
    means = [float(v) for v in config["mean"]]
    stds = [float(v) for v in config["std"]]
    if not bands or len(bands) != len(means) or len(bands) != len(stds):
        raise ValueError("Normalization JSON must have equally sized nonempty bands, mean, std lists.")
    if len(set(bands)) != len(bands) or min(bands) < 1:
        raise ValueError("Raster bands must be unique, 1-based indices.")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(stds)) or any(v <= 0 for v in stds):
        raise ValueError("Normalization means/stds must be finite, and stds positive.")
    return bands, means, stds

# Segmentation class weights: [negative, positive].
SEGMENTATION_CLASS_WEIGHTS = [1.5862069, 0.4137931]


# ============================================================
# CLI
# ============================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("mode", choices=["train", "eval"])

    paths = parser.add_argument_group("paths")
    paths.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("PFAS_DATA_ROOT", "./data")),
        help="Root containing the train/test split directories.",
    )
    paths.add_argument(
        "--normalization-json", type=Path, default=None,
        help="Year-specific JSON containing 1-based bands, mean, and std arrays. "
             "Without this, built-in 2008/29-band statistics are used.",
    )
    paths.add_argument("--train-subdir", default="train")
    paths.add_argument("--test-subdir", default="test")
    paths.add_argument("--image-subdir", default="images_flowdir_arc")
    paths.add_argument("--label-subdir", default="masks")
    paths.add_argument("--sparse-label-subdir", default="updated_masks_sparse")
    paths.add_argument("--noise-mask-subdir", default="noise_masks")
    paths.add_argument(
        "--advisory-csv",
        default=os.environ.get("PFAS_ADVISORY_CSV"),
        help="CSV with columns image_name, species, pfos_ng_g.",
    )
    paths.add_argument(
        "--test-advisory-csv",
        default=None,
        help="Defaults to --advisory-csv.",
    )
    paths.add_argument(
        "--pretrained",
        default=os.environ.get("PFAS_PRETRAINED_ENCODER"),
        help="Masked-autoencoder encoder checkpoint.",
    )
    paths.add_argument("--output-dir", type=Path, default=Path("./runs"))
    paths.add_argument("--run-name", default="focus_dfl")
    paths.add_argument(
        "--checkpoint", type=Path, default=None, help="Checkpoint to evaluate."
    )

    model_group = parser.add_argument_group("model")
    model_group.add_argument("--img-size", type=int, default=256)
    model_group.add_argument("--patch-size", type=int, default=16)
    model_group.add_argument(
        "--in-chans", type=int, default=None,
        help="Optional channel count check; otherwise inferred from bands.",
    )
    model_group.add_argument("--num-classes", type=int, default=1)
    model_group.add_argument(
        "--advisory-context-mode",
        choices=["local", "euclidean", "hydrologic"],
        default="hydrologic",
        help="Advisory-context ablation switch.",
    )
    model_group.add_argument(
        "--flow-refinement",
        choices=["spatial", "d8", "both"],
        default=None,
        help="Enable D8 feature refinement (off by default).",
    )

    context = parser.add_argument_group("context")
    context.add_argument("--max-context-points", type=int, default=64)
    context.add_argument("--max-upstream-steps", type=int, default=8)
    context.add_argument("--max-downstream-steps", type=int, default=0)
    context.add_argument("--euclidean-radius", type=int, default=5)

    optim_group = parser.add_argument_group("optimization")
    optim_group.add_argument("--epochs", type=int, default=100)
    optim_group.add_argument("--batch-size", type=int, default=4)
    optim_group.add_argument("--num-workers", type=int, default=7)
    optim_group.add_argument("--lr", type=float, default=5e-4)
    optim_group.add_argument("--weight-decay", type=float, default=1e-5)
    optim_group.add_argument("--pct-start", type=float, default=0.4)
    optim_group.add_argument("--seed", type=int, default=32)

    dfl = parser.add_argument_group("decision-focused loss")
    dfl.add_argument(
        "--lambda-concentration",
        type=float,
        default=0.0,
        help="Weight on the concentration-regression term.",
    )
    dfl.add_argument(
        "--lambda-decision",
        type=float,
        default=0.20,
        help="Set to 0.0 for the concentration-only multitask baseline.",
    )
    dfl.add_argument("--rfd", type=float, default=1.0e-7, help="RfD in mg/kg/day.")
    dfl.add_argument("--body-weight-kg", type=float, default=80.0)
    dfl.add_argument("--meal-size-g", type=float, default=227.0)
    dfl.add_argument("--relative-source-contribution", type=float, default=0.80)
    dfl.add_argument("--max-meals-per-month", type=float, default=16.0)
    dfl.add_argument("--unsafe-cost", type=float, default=3.0)
    dfl.add_argument("--overprotective-cost", type=float, default=1.0)

    eval_group = parser.add_argument_group("evaluation")
    eval_group.add_argument("--segmentation-threshold", type=float, default=0.75)
    eval_group.add_argument(
        "--export-predictions-csv", type=Path, default=None,
        help="Write per-fish observed and predicted concentrations and consumption decisions to CSV.",
    )
    eval_group.add_argument(
        "--nondetect-value",
        type=float,
        default=None,
        help="MDL/sqrt(2) substitution value for this year; excluded from metrics.",
    )

    args = parser.parse_args(argv)

    if not args.advisory_csv:
        parser.error("--advisory-csv is required (or set PFAS_ADVISORY_CSV).")
    if args.test_advisory_csv is None:
        args.test_advisory_csv = args.advisory_csv
    if args.mode == "eval" and args.checkpoint is None:
        parser.error("--checkpoint is required in eval mode.")

    return args


def build_dataset(
    args: argparse.Namespace,
    split_subdir: str,
    advisory_csv: str,
    species_to_id: Dict[str, int],
) -> MultibandTiffAdvisoryDataset:
    split_root = args.data_root / split_subdir
    return MultibandTiffAdvisoryDataset(
        image_dir=split_root / args.image_subdir,
        label_dir=split_root / args.label_subdir,
        sparse_label_dir=split_root / args.sparse_label_subdir,
        bands=args.bands,
        data_mean=args.data_mean,
        data_std=args.data_std,
        advisory_csv=advisory_csv,
        species_to_id=species_to_id,
        context_mode=args.advisory_context_mode,
        max_context_points=args.max_context_points,
        max_upstream_steps=args.max_upstream_steps,
        max_downstream_steps=args.max_downstream_steps,
        euclidean_radius=args.euclidean_radius,
    )


def build_model(
    args: argparse.Namespace, num_species: int, pretrained: Optional[str]
) -> TemporalViTModel:
    return TemporalViTModel(
        num_classes=args.num_classes,
        num_species=num_species,
        img_size=args.img_size,
        patch_size=args.patch_size,
        in_chans=args.in_chans,
        pretrained=pretrained,
        advisory_context_mode=args.advisory_context_mode,
        flow_refinement_mode=args.flow_refinement,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    args.bands, args.data_mean, args.data_std = load_raster_normalization(
        args.normalization_json
    )
    if args.in_chans is not None and args.in_chans != len(args.bands):
        raise ValueError(
            f"--in-chans={args.in_chans} but selected {len(args.bands)} bands."
        )
    args.in_chans = len(args.bands)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(args.output_dir / f"{args.run_name}.log")
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    logger.info("Advisory context mode: %s", args.advisory_context_mode)
    logger.info("Raster channels: %d; normalization: %s", args.in_chans,
                args.normalization_json or "built-in 2008/29-band defaults")

    dfl_config = ContinuousDFLConfig(
        rfd_mg_per_kg_day=args.rfd,
        body_weight_kg=args.body_weight_kg,
        meal_size_g=args.meal_size_g,
        relative_source_contribution=args.relative_source_contribution,
        max_meals_per_month=args.max_meals_per_month,
        unsafe_cost=args.unsafe_cost,
        overprotective_cost=args.overprotective_cost,
        lambda_concentration=args.lambda_concentration,
        lambda_decision=args.lambda_decision,
    ).validate()

    if (args.mode == "train" and dfl_config.lambda_concentration == 0
            and dfl_config.lambda_decision == 0):
        logger.warning("No advisory supervision: concentration and decision loss weights are zero. "
                       "For concentration-only use --lambda-concentration 0.20 --lambda-decision 0; "
                       "for FOCUS use --lambda-concentration 0 --lambda-decision 0.20.")

    # Vocabulary comes from training data only; unseen species map to ID 0.
    species_to_id = make_species_vocabulary(args.advisory_csv)
    logger.info("Species vocabulary size: %d", len(species_to_id))

    test_dataset = build_dataset(
        args, args.test_subdir, args.test_advisory_csv, species_to_id
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if args.mode == "train":
        train_dataset = build_dataset(
            args, args.train_subdir, args.advisory_csv, species_to_id
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        model = build_model(args, len(species_to_id), args.pretrained).to(device)

        segmentation_criterion = NoiseWeightedFocalLoss(
            noise_mask_subdir=args.noise_mask_subdir,
            class_weights=SEGMENTATION_CLASS_WEIGHTS,
        ).to(device)
        advisory_criterion = ContinuousMealDecisionFocusedLoss(dfl_config).to(device)

        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.999),
            weight_decay=args.weight_decay,
        )
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=len(train_loader) * args.epochs,
            pct_start=args.pct_start,
            anneal_strategy="cos",
        )

        checkpoint_path, _ = train(
            model=model,
            train_loader=train_loader,
            segmentation_criterion=segmentation_criterion,
            advisory_criterion=advisory_criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            dfl_config=dfl_config,
            device=device,
            num_epochs=args.epochs,
            output_dir=args.output_dir,
            run_name=args.run_name,
        )
    else:
        checkpoint_path = args.checkpoint
        model = build_model(args, len(species_to_id), pretrained=None).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    logger.info("Evaluating %s", checkpoint_path)

    segmentation_metrics = evaluate_segmentation_branch(
        model, test_loader, device, threshold=args.segmentation_threshold
    )
    logger.info("Segmentation metrics: %s", segmentation_metrics)

    decision_metrics = evaluate_decision_branch(
        model=model,
        data_loader=test_loader,
        dfl_config=dfl_config,
        device=device,
        nondetect_value_ng_g=args.nondetect_value,
        export_predictions_csv=args.export_predictions_csv,
    )
    logger.info("Continuous DFL test metrics (detected only):")
    for name, value in decision_metrics.items():
        logger.info("  %s: %s", name, value)

    # For a fair concentration-only baseline: --lambda-concentration 0.20 --lambda-decision 0.0.
    # FOCUS decision-only head: --lambda-concentration 0.0 --lambda-decision 0.20.
    # Hold architecture, training split, seed, and raster normalization fixed.


if __name__ == "__main__":
    main()
