# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Configuration of the pplx-embed-v2-context-0.6b vision tower (HF `Qwen3_5VisionConfig`) on TTNN.

`VisionConfig` mirrors the checkpoint's `vision_config` (nothing shrunk or patched) and fails on
anything this implementation does not cover. `VisionPrecisionConfig` holds the dtypes / fidelity.
`load_vision_config` / `load_vision_state_dict` read the pinned snapshot (setup only).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import TILE, _ckc, round_up

VISION_PREFIX = "visual."
# Processor bounds the model's prepare_images uses (PplxContextualModel.prepare_images defaults).
MIN_PIXELS = 16384
MAX_PIXELS = 1800000


@dataclass(frozen=True)
class VisionConfig:
    depth: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    hidden_act: str
    in_channels: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    out_hidden_size: int
    num_position_embeddings: int
    deepstack_visual_indexes: tuple[int, ...] = ()
    layer_norm_eps: float = 1e-6  # nn.LayerNorm(eps=1e-6) in Qwen3_5VisionBlock / PatchMerger (not in config)
    rope_theta: float = 10000.0  # Qwen3_5VisionRotaryEmbedding default

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        """Flattened patch length: in_channels * temporal_patch_size * patch_size^2 (= 1536)."""
        return self.in_channels * self.temporal_patch_size * self.patch_size**2

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge_size**2

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.merge_unit

    @property
    def grid_per_side(self) -> int:
        return int(self.num_position_embeddings**0.5)

    @property
    def rotary_freqs(self) -> int:
        """Frequencies per axis: Qwen3_5VisionRotaryEmbedding(head_dim // 2) has (head_dim // 2) / 2."""
        return self.head_dim // 4

    @classmethod
    def from_hf(cls, vc: dict) -> "VisionConfig":
        cfg = cls(
            depth=vc["depth"],
            hidden_size=vc["hidden_size"],
            num_heads=vc["num_heads"],
            intermediate_size=vc["intermediate_size"],
            hidden_act=vc["hidden_act"],
            in_channels=vc["in_channels"],
            patch_size=vc["patch_size"],
            temporal_patch_size=vc["temporal_patch_size"],
            spatial_merge_size=vc["spatial_merge_size"],
            out_hidden_size=vc["out_hidden_size"],
            num_position_embeddings=vc["num_position_embeddings"],
            deepstack_visual_indexes=tuple(vc.get("deepstack_visual_indexes", ())),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.deepstack_visual_indexes:
            raise ValueError("deepstack visual features are not implemented (this checkpoint has none)")
        if self.hidden_act != "gelu_pytorch_tanh":
            raise ValueError(f"vision hidden_act {self.hidden_act} not implemented")
        if self.grid_per_side**2 != self.num_position_embeddings:
            raise ValueError("num_position_embeddings must be a square")
        if self.head_dim % (2 * TILE):
            raise ValueError("head_dim must split into two tile-aligned rotate-half halves")
        if self.spatial_merge_size != 2:
            raise ValueError("the merge layout (TILE-row padding by 32) assumes spatial_merge_size 2")


def load_vision_config(snapshot: Path) -> VisionConfig:
    with open(snapshot / "config.json") as f:
        return VisionConfig.from_hf(json.load(f)["vision_config"])


def load_vision_state_dict(snapshot: Path) -> dict[str, torch.Tensor]:
    """Vision-tower tensors with the `visual.` prefix stripped (fp32, as stored)."""
    from safetensors.torch import load_file

    state = {}
    for shard in sorted(snapshot.glob("model*.safetensors")):
        for k, v in load_file(str(shard)).items():
            if k.startswith(VISION_PREFIX):
                state[k[len(VISION_PREFIX) :]] = v
    if not state:
        raise FileNotFoundError(f"no {VISION_PREFIX}* tensors under {snapshot}")
    return state


def max_patches_per_image(cfg: VisionConfig, max_pixels: int = MAX_PIXELS) -> int:
    """Largest padded per-image patch count the processor bound allows (max_pixels / patch^2, TILE padded)."""
    return round_up(max_pixels // cfg.patch_size**2, TILE)


@dataclass
class VisionPrecisionConfig:
    """Dtypes and fidelity of the functional vision path.

    residual_dtype: residual stream between blocks (and of the tower output).
    activation_dtype: input of the MLP / merger / proj matmuls (norm2 and merger-norm outputs, gelu
        outputs, attention output).
    attn_input_dtype: norm1 output = qkv projection input.
    patch_embed_input_dtype: dtype of the pixel patches fed to the patch-embed matmul.
    Position/rotary tables are gathered as bf16 hi + lo pairs and summed in fp32 (ttnn.embedding only
    takes bf16 tables), which reproduces the fp32 tables to ~2^-16 relative.

    Why the defaults are this precise: block 0 has attention logits up to |s| = 479027 (head 5) and
    2e4-5e4 in 9 of its 12 heads (dog_512), so q / k need close to fp32 accuracy or the softmax picks
    other keys. Matmul facts (P2 probes): ttnn.matmul truncates float32 operands toward zero to ~10
    mantissa bits (1 + 0.97 * 2^-7 -> 1.0068; a positive self-dot comes out 1.04e-3 low), device
    fp32 -> bf16 typecasts round to nearest even, and even bf16-exact operands give 3.1e-4 relative
    output error (any K). Splitting an fp32 operand into bf16 parts (RNE) and summing the partial
    products removes the truncation bias and most of the rounding error:
      weight_precision / qkv_precision: "bf16" | "fp32" | "bf16x2" | "bf16x3" (tt/vision/linear.py).
      attn_precision: "bf16" | "fp32" | "bf16x3" (q, k, v, e in 2 bf16 parts; scores from the 3
          leading products) | "bf16x6" (q, k in 3 parts, 6 score products; v, e in 2 parts).
    layer_norm_impl: "composite" (two-pass from ttnn.mean, ~1e-7 rel) | "ttnn" (ttnn.layer_norm,
        1.9e-3 to 3.1e-3 rel on these residual streams).
    Attention: exact softmax from fp32-accumulating matmuls per image and query block (the text
    stack's `_attention_matmul` scheme); attn_score_budget_bytes caps one fp32 score block.

    Tower-output PCC vs HF fp32 (measured, P2 work_log "precision sweep"):
      max_pixels / cat_640x480 / ocr_248x76 / dog_512
      all bf16 operands, ttnn LN        0.995531 / 0.999217 / 0.999298 / 0.999650
      fp32 attn + fp32 weights          0.998571 / 0.999006 / 0.998048 / 0.999559
      defaults                          0.999599 / 0.999936 / 0.999961 / 0.999954
    """

    residual_dtype: ttnn.DataType = ttnn.float32
    activation_dtype: ttnn.DataType = ttnn.bfloat16
    weight_precision: str = "bf16x2"
    qkv_precision: str = "bf16x3"
    attn_input_dtype: ttnn.DataType = ttnn.float32  # norm1 output (the qkv projection input)
    patch_embed_input_dtype: ttnn.DataType = ttnn.float32
    attn_precision: str = "bf16x6"
    layer_norm_impl: str = "composite"
    bias_dtype: ttnn.DataType = ttnn.float32
    norm_weight_dtype: ttnn.DataType = ttnn.float32
    fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
    attn_score_budget_bytes: int = 2 * 1024**3
    ckc: ttnn.WormholeComputeKernelConfig = field(init=False)

    def __post_init__(self):
        for name in ("weight_precision", "qkv_precision"):
            if getattr(self, name) not in ("bf16", "fp32", "bf16x2", "bf16x3"):
                raise ValueError(f"{name} {getattr(self, name)}")
        if self.attn_precision not in ("bf16", "fp32", "bf16x3", "bf16x6"):
            raise ValueError(f"attn_precision {self.attn_precision}")
        if self.layer_norm_impl not in ("composite", "ttnn"):
            raise ValueError(f"layer_norm_impl {self.layer_norm_impl}")
        self.ckc = _ckc(self.fidelity)
