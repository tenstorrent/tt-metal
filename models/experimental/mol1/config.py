# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model and parallel configuration dataclasses for Mol-1 (mol-1-base)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Optional

import ttnn
from models.experimental.mol1.ops.common import Mol1OpPrecision


@dataclass(frozen=True)
class Mol1ParallelConfig:
    """Parallelism config for Blackhole QuietBox (2x2, 4 chips) with clean 1x1 fallback."""

    mesh_shape: tuple[int, int] = (1, 1)
    pair_row_parallel: int = 1
    sample_dp: int = 1

    @property
    def num_devices(self) -> int:
        return self.mesh_shape[0] * self.mesh_shape[1]

    @classmethod
    def single_device(cls) -> "Mol1ParallelConfig":
        return cls(mesh_shape=(1, 1), pair_row_parallel=1, sample_dp=1)

    @classmethod
    def quietbox_2x2(cls) -> "Mol1ParallelConfig":
        return cls(mesh_shape=(2, 2), pair_row_parallel=4, sample_dp=4)


@dataclass(frozen=True)
class Mol1Config:
    """Architecture configuration matching upstream ``molence/Mol-1`` ``mol-1-base``."""

    # Core trunk dimensions
    c_s: int = 384
    c_z: int = 448
    c_z_pairmixer: int = 448
    c_z_pairformer: int = 320
    c_s_inputs: int = 449
    c_atom: int = 128
    c_atompair: int = 16
    c_token_trunk: int = 384
    c_token_diffusion: int = 768
    hidden_scale_up: bool = True
    max_atoms_per_token: int = 24
    no_bins: int = 64

    # RelativePositionEncoding
    r_max: int = 32
    s_max: int = 2

    # TemplateEmbedder
    template_n_blocks: int = 2
    template_c: int = 64
    template_num_intermediate_factor: int = 2

    # MSAModule
    msa_n_blocks: int = 4
    msa_c_m: int = 192
    msa_c_hidden_opm: int = 32
    msa_c_pwa: int = 8
    msa_n_heads_pwa: int = 8
    msa_chunk_size: int = 2048

    # PairformerStack
    pairformer_n_blocks: int = 48
    pairformer_n_pairmixer_blocks: int = 8
    pairformer_n_heads: int = 16
    pairformer_num_intermediate_factor: int = 4

    # DiffusionModule
    sigma_data: float = 16.0
    c_noise_embedding: int = 256
    atom_encoder_n_blocks: int = 3
    atom_encoder_n_heads: int = 4
    diffusion_transformer_n_blocks: int = 24
    diffusion_transformer_n_heads: int = 16
    atom_decoder_n_blocks: int = 3
    atom_decoder_n_heads: int = 4
    n_queries_local: int = 32
    n_keys_local: int = 128

    # ConfidenceHead
    confidence_n_blocks: int = 4
    confidence_b_pae: int = 64
    confidence_b_pde: int = 64
    confidence_b_plddt: int = 50
    confidence_b_resolved: int = 2
    distance_bin_start: float = 3.25
    distance_bin_end: float = 52.0
    distance_bin_step: float = 1.25

    # Precision mode: "lossless" (default) vs "low_precision" (opt-in via Mol1Config.low_precision(),
    # create_pipeline(..., precision_mode="low_precision"), or MOL1_LOW_PRECISION=1).
    # Lossless default precision (per spec.yaml & mol/runner/inference.py for N <= 2560):
    # Heavy 2D pair compute (TriMul, TriAtt, PairTransition, MSA, Template) runs in BF16 while
    # trunk residual streams (s, z, m) and the lightweight 1D single track (APB, SingleTransition,
    # <0.5% of trunk FLOPs) run in FP32 so trained Mol-1 outlier activations (|z|~2048, |m|~11072,
    # |s|~307200) never suffer BF16 ULP truncation before ConfidenceHead clamp(-512, 512).
    precision_mode: str = "lossless"
    trunk_dtype: ttnn.DataType = ttnn.bfloat16
    trunk_residual_dtype: ttnn.DataType = ttnn.float32
    trunk_single_dtype: ttnn.DataType = ttnn.float32
    diffusion_dtype: ttnn.DataType = ttnn.float32
    diffusion_residual_dtype: ttnn.DataType = ttnn.float32
    confidence_dtype: ttnn.DataType = ttnn.float32
    confidence_single_dtype: ttnn.DataType = ttnn.float32
    distogram_dtype: ttnn.DataType = ttnn.float32
    trunk_precision: Optional[Mol1OpPrecision] = None
    diffusion_precision: Optional[Mol1OpPrecision] = None
    confidence_precision: Optional[Mol1OpPrecision] = None

    @classmethod
    def lossless(cls) -> "Mol1Config":
        """Return the default lossless Mol-1 configuration."""
        return cls()

    @classmethod
    def low_precision(cls) -> "Mol1Config":
        """Return the flag-selectable low-precision Mol-1 configuration (all 8 spec.yaml gates verified).

        Combines:
          - Trunk: Streaming SDPA v2 (fp32_dest_acc_en=False, exp_approx_mode=True, HiFi2) +
            BFP8_B linear weights with HiFi2 (keeping FP32 residual streams s/z/m, FP32 1D single
            track, and HiFi4 Welford LayerNorm intact).
          - Diffusion: BF16 DiffusionTransformer + BF16 AtomTransformer with fused SDPA
            (output_concat_heads=True, HiFi3, fp32_dest_acc_en=True) + BFP8_B linear weights +
            FP32 outer EDM schedule / coordinate updates / residual stream + 200-step trace capture.
          - ConfidenceHead: BF16 4-block Pairformer with Streaming SDPA v2 + BFP8_B linear weights,
            FP32 residual stream, FP32 1D single track, and FP32 final logit heads.
        """
        def _parse_fid(env_name: str, default: ttnn.MathFidelity) -> ttnn.MathFidelity:
            v = os.environ.get(env_name, "").strip().lower()
            if v == "lofi":
                return ttnn.MathFidelity.LoFi
            if v == "hifi2":
                return ttnn.MathFidelity.HiFi2
            if v == "hifi3":
                return ttnn.MathFidelity.HiFi3
            if v == "hifi4":
                return ttnn.MathFidelity.HiFi4
            return default

        def _parse_wdt(env_name: str, default: ttnn.DataType) -> ttnn.DataType:
            v = os.environ.get(env_name, "").strip().lower()
            if v in ("bf16", "bfloat16"):
                return ttnn.bfloat16
            if v in ("bfp8", "bfp8_b", "bfloat8_b"):
                return ttnn.bfloat8_b
            return default

        def _parse_bool(env_name: str, default: bool) -> bool:
            v = os.environ.get(env_name, "").strip().lower()
            if v in ("1", "true", "yes"):
                return True
            if v in ("0", "false", "no"):
                return False
            return default

        trunk_prec = Mol1OpPrecision(
            weight_dtype=_parse_wdt("MOL1_LP_TRUNK_WEIGHT", ttnn.bfloat8_b),
            math_fidelity=_parse_fid("MOL1_LP_TRUNK_FIDELITY", ttnn.MathFidelity.HiFi2),
            mm_fp32_dest_acc=_parse_bool("MOL1_LP_TRUNK_MM_FP32D", True),
            bmm_math_fidelity=_parse_fid("MOL1_LP_TRUNK_BMM_FIDELITY", ttnn.MathFidelity.HiFi2),
            bmm_fp32_dest_acc=_parse_bool("MOL1_LP_TRUNK_BMM_FP32D", True),
            sdpa_math_fidelity=_parse_fid("MOL1_LP_TRUNK_SDPA_FIDELITY", ttnn.MathFidelity.HiFi2),
            sdpa_fp32_dest_acc=_parse_bool("MOL1_LP_TRUNK_SDPA_FP32D", False),
            sdpa_exp_approx=_parse_bool("MOL1_LP_TRUNK_SDPA_APPROX", True),
        )
        diff_prec = Mol1OpPrecision(
            weight_dtype=_parse_wdt("MOL1_LP_DIFF_WEIGHT", ttnn.bfloat8_b),
            math_fidelity=_parse_fid("MOL1_LP_DIFF_FIDELITY", ttnn.MathFidelity.HiFi3),
            mm_fp32_dest_acc=_parse_bool("MOL1_LP_DIFF_MM_FP32D", True),
            sdpa_math_fidelity=_parse_fid("MOL1_LP_DIFF_SDPA_FIDELITY", ttnn.MathFidelity.HiFi3),
            sdpa_fp32_dest_acc=_parse_bool("MOL1_LP_DIFF_SDPA_FP32D", True),
            sdpa_exp_approx=_parse_bool("MOL1_LP_DIFF_SDPA_APPROX", False),
        )
        conf_prec = Mol1OpPrecision(
            weight_dtype=_parse_wdt("MOL1_LP_CONF_WEIGHT", ttnn.bfloat8_b),
            math_fidelity=_parse_fid("MOL1_LP_CONF_FIDELITY", ttnn.MathFidelity.HiFi2),
            mm_fp32_dest_acc=_parse_bool("MOL1_LP_CONF_MM_FP32D", True),
            bmm_math_fidelity=_parse_fid("MOL1_LP_CONF_BMM_FIDELITY", ttnn.MathFidelity.HiFi2),
            bmm_fp32_dest_acc=_parse_bool("MOL1_LP_CONF_BMM_FP32D", True),
            sdpa_math_fidelity=_parse_fid("MOL1_LP_CONF_SDPA_FIDELITY", ttnn.MathFidelity.HiFi2),
            sdpa_fp32_dest_acc=_parse_bool("MOL1_LP_CONF_SDPA_FP32D", False),
            sdpa_exp_approx=_parse_bool("MOL1_LP_CONF_SDPA_APPROX", True),
        )
        diff_resid = ttnn.float32 if _parse_bool("MOL1_LP_DIFF_FP32_RESID", True) else ttnn.bfloat16
        return cls(
            precision_mode="low_precision",
            trunk_dtype=ttnn.bfloat16,
            trunk_residual_dtype=ttnn.float32,
            trunk_single_dtype=ttnn.float32,
            diffusion_dtype=ttnn.bfloat16,
            diffusion_residual_dtype=diff_resid,
            confidence_dtype=ttnn.bfloat16,
            confidence_single_dtype=ttnn.float32,
            distogram_dtype=ttnn.float32,
            trunk_precision=trunk_prec,
            diffusion_precision=diff_prec,
            confidence_precision=conf_prec,
        )


def resolve_mol1_config(
    config: Optional[Mol1Config] = None,
    precision_mode: Optional[str] = None,
) -> Mol1Config:
    """Resolve ``Mol1Config`` from explicit config, ``precision_mode``, or ``MOL1_LOW_PRECISION`` env var."""
    if config is not None:
        if precision_mode is not None and precision_mode != config.precision_mode:
            raise ValueError(
                f"Conflicting config.precision_mode={config.precision_mode!r} and precision_mode={precision_mode!r}"
            )
        return config
    if precision_mode is not None:
        mode = precision_mode.strip().lower()
        if mode == "lossless":
            return Mol1Config.lossless()
        if mode == "low_precision":
            return Mol1Config.low_precision()
        raise ValueError(f"Unsupported precision_mode={precision_mode!r}; expected 'lossless' or 'low_precision'")
    if os.environ.get("MOL1_LOW_PRECISION", "0").strip().lower() in ("1", "true", "yes"):
        return Mol1Config.low_precision()
    return Mol1Config.lossless()
