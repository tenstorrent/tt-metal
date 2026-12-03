# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Configuration dataclasses for the pplx-embed-v2-context-0.6b text encoder on TTNN.

`TextConfig` mirrors the fields of the HF `Qwen3_5TextConfig` the TTNN modules read (nothing is
shrunk or patched: every field comes from the checkpoint's config.json). `PrecisionConfig` holds the
dtypes and compute-kernel fidelity the functional modules run with.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ttnn

TILE = 32

HF_MODEL_ID = "perplexity-ai/pplx-embed-v2-context-0.6b"
HF_REVISION = "6d1fddab0a18478acc0a51edd1e81333fe441095"


def round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


@dataclass(frozen=True)
class TextConfig:
    """Text-encoder hyper-parameters (HF `text_config`)."""

    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    # Gated full attention
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attn_output_gate: bool
    rope_theta: float
    partial_rotary_factor: float
    mrope_section: tuple[int, int, int]
    mrope_interleaved: bool
    max_position_embeddings: int
    is_causal: bool
    # Gated DeltaNet (linear attention)
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    hidden_act: str = "silu"

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @classmethod
    def from_hf(cls, text_config) -> "TextConfig":
        """Build from an HF `Qwen3_5TextConfig` object or its dict form."""
        get = (
            (lambda k, d=None: text_config.get(k, d))
            if isinstance(text_config, dict)
            else (lambda k, d=None: getattr(text_config, k, d))
        )
        rope = get("rope_parameters") or {}
        cfg = cls(
            hidden_size=get("hidden_size"),
            num_hidden_layers=get("num_hidden_layers"),
            layer_types=tuple(get("layer_types")),
            intermediate_size=get("intermediate_size"),
            vocab_size=get("vocab_size"),
            rms_norm_eps=get("rms_norm_eps"),
            num_attention_heads=get("num_attention_heads"),
            num_key_value_heads=get("num_key_value_heads"),
            head_dim=get("head_dim"),
            attn_output_gate=bool(get("attn_output_gate", True)),
            rope_theta=float(rope["rope_theta"]),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", get("partial_rotary_factor", 1.0))),
            mrope_section=tuple(rope.get("mrope_section", (11, 11, 10))),
            mrope_interleaved=bool(rope.get("mrope_interleaved", True)),
            max_position_embeddings=get("max_position_embeddings"),
            is_causal=bool(get("is_causal", True)),
            linear_num_key_heads=get("linear_num_key_heads"),
            linear_num_value_heads=get("linear_num_value_heads"),
            linear_key_head_dim=get("linear_key_head_dim"),
            linear_value_head_dim=get("linear_value_head_dim"),
            linear_conv_kernel_dim=get("linear_conv_kernel_dim"),
            hidden_act=get("hidden_act", "silu"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Fail on configs this implementation does not cover (no silent patching)."""
        if not self.attn_output_gate:
            raise ValueError("only attn_output_gate=True is implemented")
        if self.is_causal:
            raise ValueError("pplx-embed-v2-context runs bidirectional full attention (is_causal=False)")
        if not self.mrope_interleaved:
            raise ValueError("only interleaved MRoPE is implemented")
        if sum(self.mrope_section) * 2 != self.rotary_dim:
            raise ValueError(f"mrope_section {self.mrope_section} does not cover rotary_dim {self.rotary_dim}")
        if self.hidden_act != "silu":
            raise ValueError(f"hidden_act {self.hidden_act} not implemented")
        if self.linear_conv_kernel_dim != 4:
            raise ValueError("the causal conv is written for kernel size 4")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("value heads must be a multiple of key heads")
        if self.rotary_dim % (2 * TILE):
            raise ValueError("rotary_dim must split into two tile-aligned halves")
        for t in self.layer_types:
            if t not in ("linear_attention", "full_attention"):
                raise ValueError(f"unknown layer type {t}")


def _ckc(fidelity) -> ttnn.WormholeComputeKernelConfig:
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


@dataclass
class PrecisionConfig:
    """Dtypes and fidelity of the functional text path.

    residual_dtype: dtype of the residual stream between layers (and of the final output).
    activation_dtype: dtype of the activations fed to the projection matmuls.
    weight_dtype: dtype of the projection weights.
    q/k/v entering SDPA and the GDN kernel are always bfloat16 (both kernels only accept bf16 inputs).

    sdpa_q_chunk / sdpa_k_chunk: SDPA keeps its running output and softmax statistics in bfloat16
    between K chunks (sdpa_program_factory.cpp: im_df = Float16_b), so its error grows with the
    number of K chunks. Measured on layer 1 at 8192 tokens (kernel output vs exact attention on the
    same bf16 q/k/v): q128/k128 rel 1.21e-2, q64/k64 1.76e-2, q128/k256 8.0e-3, q32/k512 5.4e-3;
    q64/k512 and k >= 1024 exceed L1 at head_dim 256. Hence q32/k512 when attention_impl = "sdpa".

    attention_impl: "matmul" (default) = exact-softmax attention from fp32-accumulating matmuls per
    query block (GatedAttention._attention_matmul); "sdpa" = the SDPA kernel. On random inputs vs exact
    attention (probe_attn): SDPA q32/k512 rel 1.5e-2 at 32768 keys and 1.26e-1 at 262144; the matmul
    path 1.7e-3 at 32768. Stack at 65536 (gdn_chunk 32): PCC 0.985064 -> 0.994856 (P1b work_log).
    attn_score_budget_bytes: DRAM cap of one fp32 score block (sets the query block size).

    gdn_chunk: chunk_gated_delta_rule chunk size. 64 (default) halves the kernel's position-growing
    error on slowly decaying heads (P1a probe); it runs the rank-4 path with q/k L2-normalized by
    ttnn.rms_norm. 32 runs the flat path with the in-kernel norm. Stack at 65536: 0.985064 -> 0.987207;
    with matmul attention 0.997854.

    gdn_conv_kernel: False (default) = the GDN causal conv + silu as stock ttnn ops (untilize, pad, 4
    shifted slices, tilize, fp32 multiply/add, silu); True = the model-local generic_op
    tt/custom_ops/causal_conv1d_silu (one pass in TILE layout, same SFPU fp32 arithmetic in the same
    order: bit-identical to the stock path in its standalone harness). Used only for a step that starts
    a sequence and keeps no conv history (one token chunk); other steps keep the stock path.
    """

    residual_dtype: ttnn.DataType = ttnn.float32
    activation_dtype: ttnn.DataType = ttnn.bfloat16
    weight_dtype: ttnn.DataType = ttnn.bfloat16
    norm_weight_dtype: ttnn.DataType = ttnn.float32
    matmul_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
    sdpa_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
    elementwise_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
    sdpa_q_chunk: int = 32
    sdpa_k_chunk: int = 512
    # Long-context token chunking (TextModel.prepare_inputs default): GDN recurrence steps of this many
    # tokens (state + conv history carried) and MLP blocks of this many rows. Exact (see README).
    token_chunk: int | None = 16384
    gdn_chunk: int = 64
    attention_impl: str = "matmul"
    attn_score_budget_bytes: int = 2 * 1024**3
    gdn_conv_kernel: bool = False
    matmul_ckc: ttnn.WormholeComputeKernelConfig = field(init=False)
    sdpa_ckc: ttnn.WormholeComputeKernelConfig = field(init=False)
    norm_ckc: ttnn.WormholeComputeKernelConfig = field(init=False)

    def __post_init__(self):
        self.matmul_ckc = _ckc(self.matmul_fidelity)
        self.sdpa_ckc = _ckc(self.sdpa_fidelity)
        self.norm_ckc = _ckc(self.elementwise_fidelity)
