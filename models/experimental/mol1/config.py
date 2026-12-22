# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model and parallel configuration dataclasses for Mol-1 (mol-1-base)."""

from __future__ import annotations

from dataclasses import dataclass

import ttnn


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

    # Lossless default precision (per spec.yaml & mol/runner/inference.py for N <= 2560):
    # Heavy 2D pair compute (TriMul, TriAtt, PairTransition, MSA, Template) runs in BF16 while
    # trunk residual streams (s, z, m) and the lightweight 1D single track (APB, SingleTransition,
    # <0.5% of trunk FLOPs) run in FP32 so trained Mol-1 outlier activations (|z|~2048, |m|~11072,
    # |s|~307200) never suffer BF16 ULP truncation before ConfidenceHead clamp(-512, 512).
    trunk_dtype: ttnn.DataType = ttnn.bfloat16
    trunk_residual_dtype: ttnn.DataType = ttnn.float32
    trunk_single_dtype: ttnn.DataType = ttnn.float32
    diffusion_dtype: ttnn.DataType = ttnn.float32
    confidence_dtype: ttnn.DataType = ttnn.float32
    distogram_dtype: ttnn.DataType = ttnn.float32
