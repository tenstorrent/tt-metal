# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image DiT (`DiffusionTransformer` of github.com/inclusionAI/Ming-Image, `diffusion/transformer.py`).

Single-stream S3-DiT: dim 3840, 30 heads of 128, SwiGLU 10240, 2 noise-refiner blocks (image tokens, modulated),
2 context-refiner blocks (caption tokens, not modulated) and 30 main blocks over the unified [image ; caption]
sequence. Each block is

    scale_msa, gate_msa, scale_mlp, gate_mlp = adaLN_modulation(t_emb).chunk(4); gates tanh, scales 1 + s
    x = x + gate_msa * attention_norm2(attention(attention_norm1(x) * scale_msa))
    x = x + gate_mlp * ffn_norm2(feed_forward(ffn_norm1(x) * scale_mlp))

(unmodulated blocks drop the scales and gates), the same structure as Ideogram 4's block, whose parallel layout
this follows: the residual stream is [1, N / sp, dim / tp] (sequence on the SP axis, hidden on the TP axis), the four
norms are DistributedRMSNorm with the adaLN scale folded in, QK-norm + RoPE are one fused per-head norm op, and
the four matmuls are column-parallel. Heads are padded 30 -> 32 with zero heads.

Ming's RoPE is already the interleaved (complex pair) convention, so no channel permutation is needed.

Caption padding (`zero_masked`) only masks keys at the tail of a sequence:
- noise refiner: 16384 image tokens on the ring, no padding;
- context refiner: caption only, replicated on the SP axis, plain SDPA with an additive key-padding bias; it does
  not depend on the timestep, so it runs once per image (`prepare_caption`);
- main blocks: the unified sequence [image ; caption] is the ring sequence, padded at the tail to whole tiles per
  device, and `logical_n = image_len + caption_len` masks the caption padding (stage 1b, path a). The unified
  sequence is built once per forward by gathering the SP-sharded image rows, appending the caption rows and
  re-partitioning along SP.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn

from ....layers.linear import ColParallelLinear, Linear, RowParallelLinear
from ....layers.module import Module, ModuleList
from ....layers.normalization import DistributedRMSNorm, LayerNorm, RMSNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils import tensor as tensor_utils
from ....utils.matmul import agmm_worker_grid
from ....utils.mochi import get_rot_transformation_mat
from ....utils.padding import PaddingConfig, pad_weight_tensor
from ....utils.substate import pop_substate, rename_substate
from .ops import key_padding_bias_torch, unified_padded_length

ADALN_EMBED_DIM = 256


def flag_on(name: str) -> bool:
    return os.environ.get(name, "1") == "1"


def dit_topology() -> ttnn.Topology:
    """The DiT CCL topology for the fabric the mesh was opened with: Ring on the 1D ring fabric, else Linear."""
    ring = ttnn.get_fabric_config() in (ttnn.FabricConfig.FABRIC_1D_RING,)
    return ttnn.Topology.Ring if ring else ttnn.Topology.Linear
SEQ_MULTI_OF = 32  # the reference pads the caption to a multiple of 32


def _ckc(mesh_device, fidelity: ttnn.MathFidelity, fp32_acc: bool = True, packer_l1_acc: bool = True):
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=packer_l1_acc,
    )


@dataclass(frozen=True)
class MingPrecision:
    """Math fidelity of the block matmuls and the SDPA (1b: SDPA HiFi4 + fp32 accumulation); `residual_fp32` keeps
    the residual stream between blocks in fp32 (the block's own ops still read bf16). Velocity RMSE/std vs the
    fp32 model at 2048x2048 step 0: HiFi4 + fp32 residual 0.63%, HiFi2 + fp32 residual 0.99%, HiFi2 + bf16 residual
    1.00% (the bf16 CPU reference itself: 0.79%); 0.421 s vs 0.403 s / 0.393 s per forward."""

    matmul: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
    sdpa: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
    sdpa_fp32_acc: bool = True
    residual_fp32: bool = True
    # Low-precision configuration only (stage 4): storage dtype of the block linears' weights (qkv, o, ff1, ff2),
    # fp32 accumulation of their matmuls, and the dtype Q/K/V enter the SDPA in (None: bf16 as produced).
    weight_dtype: ttnn.DataType = ttnn.bfloat16
    matmul_fp32_acc: bool = True
    sdpa_input_dtype: ttnn.DataType | None = None
    sdpa_exp_approx: bool = False  # ring SDPA's approximate exp

    # MING_PRECISION / MingImagePipeline(precision=...) names; anything else is parsed by `parse`.
    # "low" (stage 4 low-precision configuration, 2048x2048 on 4x8 at 160 W): ring SDPA without fp32 accumulation
    # (HiFi4), block matmuls HiFi2 with bfloat8_b weights, bf16 residual stream. DiT forward 0.231 -> 0.142 s, image
    # 3.11 -> 2.12 s; on both spec prompts CLIP -0.17 / -0.55 vs lossless, final latents PCC 0.993 / 0.967, image PSNR
    # 36.8 / 25.3 dB, text clean (stage 4 jobs 269339, 269386).
    PRESETS = {"lossless": "", "low": "sdpa_acc=0,mm=HiFi2,res=bf16,w=bf8"}

    @classmethod
    def parse(cls, spec: str | None) -> MingPrecision:
        """A preset name ("lossless", the default; "low") or comma-separated overrides of the lossless setting,
        e.g. "mm=HiFi2,sdpa=HiFi2,sdpa_acc=0,res=bf16,w=bf8,mm_acc=0,qkv=bf8"."""
        spec = (spec or "lossless").strip()
        spec = cls.PRESETS.get(spec, spec)
        fid = lambda v: getattr(ttnn.MathFidelity, v)  # noqa: E731
        dt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
        keys = {
            "mm": ("matmul", fid),
            "sdpa": ("sdpa", fid),
            "sdpa_acc": ("sdpa_fp32_acc", lambda v: v == "1"),
            "res": ("residual_fp32", lambda v: v == "fp32"),
            "w": ("weight_dtype", dt.__getitem__),
            "mm_acc": ("matmul_fp32_acc", lambda v: v == "1"),
            "qkv": ("sdpa_input_dtype", lambda v: None if v == "bf16" else dt[v]),
            "exp": ("sdpa_exp_approx", lambda v: v == "1"),
        }
        kwargs = {}
        for item in filter(None, (s.strip() for s in spec.split(","))):
            k, _, v = item.partition("=")
            if k not in keys:
                msg = f"unknown precision key {k!r} in {spec!r} (keys: {sorted(keys)}, presets: {sorted(cls.PRESETS)})"
                raise ValueError(msg)
            field_name, conv = keys[k]
            kwargs[field_name] = conv(v)
        return cls(**kwargs)


class MingImageTransformerBlock(Module):
    """One Ming DiT block. `ring=True`: sequence sharded on the SP axis, ring SDPA masked by `logical_n`.
    `ring=False`: sequence replicated on the SP axis, plain SDPA with an additive key bias (context refiner)."""

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        norm_eps: float,
        modulation: bool,
        ring: bool,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        padding_config: PaddingConfig | None,
        precision: MingPrecision = MingPrecision(),
        q_chunk_size: int | None = None,
        k_chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.modulation = modulation
        self.ring = ring
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config
        self.padding_config = padding_config

        self.tp_factor = parallel_config.tensor_parallel.factor
        self.tp_axis = parallel_config.tensor_parallel.mesh_axis
        self.sp_factor = parallel_config.sequence_parallel.factor
        self.sp_axis = parallel_config.sequence_parallel.mesh_axis

        self.padded_heads = padding_config.target_heads if padding_config is not None else num_heads
        assert self.padded_heads % self.tp_factor == 0
        self.n_local_heads = self.padded_heads // self.tp_factor
        padded_inner = self.head_dim * self.padded_heads

        tp = dict(mesh_device=mesh_device, mesh_axis=self.tp_axis, ccl_manager=ccl_manager)
        wdt = precision.weight_dtype
        self.qkv = ColParallelLinear(dim, 3 * padded_inner, bias=False, chunks=3, dtype=wdt, **tp)
        # Column-parallel on the gathered heads: row-parallel on the local heads + reduce-scatter (as ff2) measured
        # slower on the ring (8.15 vs 7.9 ms per block, stage 4 job 269156).
        self.o = ColParallelLinear(padded_inner, dim, bias=False, dtype=wdt, **tp)

        qk = dict(embedding_dim=padded_inner, norm_eps=1e-5, norm_elementwise_affine=True, bias=False, **tp)
        self.norm_q = DistributedRMSNorm(**qk)
        self.norm_k = DistributedRMSNorm(**qk)

        def block_norm():
            return DistributedRMSNorm(
                embedding_dim=dim, norm_eps=norm_eps, norm_elementwise_affine=True, bias=False, **tp
            )

        self.attention_norm1 = block_norm()
        self.attention_norm2 = block_norm()
        self.ffn_norm1 = block_norm()
        self.ffn_norm2 = block_norm()

        self.ff1 = ColParallelLinear(dim, ffn_dim, bias=False, activation_fn="swiglu", dtype=wdt, **tp)
        # MING_FF2_ROW (default on): ff2 row-parallel (local 1280-wide K, reduce-scatter of the [N, 3840] partial
        # sums) instead of all-gathering the 10240-wide intermediate; on the Ring topology the matmul and the
        # reduce-scatter are one fused op (MING_FF2_FUSED). "0": column-parallel as in stage 2.
        self.ff2_row = os.environ.get("MING_FF2_ROW", "1")
        if self.ff2_row != "0" and self.tp_factor > 1:
            self.ff2 = RowParallelLinear(ffn_dim, dim, bias=False, dtype=wdt, **tp)
        else:
            self.ff2_row = "0"
            self.ff2 = ColParallelLinear(ffn_dim, dim, bias=False, dtype=wdt, **tp)

        self.adaln_modulation = (
            ColParallelLinear(min(dim, ADALN_EMBED_DIM), 4 * dim, bias=True, **tp) if modulation else None
        )

        # Stage 4 speed-ups, each switchable by an environment flag (read at construction, "0" = the stage 2 path):
        # - MING_AGMM: the 4 TP linears run the fused all-gather + matmul (all_gather_minimal_matmul_async), also
        #   on the Linear topology (MING_AGMM_LINEAR), instead of all_gather_async then minimal_matmul;
        # - MING_RES_FUSE: the residual gate is folded into the post-norm, which writes the fp32 residual dtype;
        # - MING_NORM_FP32_IN: the pre-norms read the fp32 residual directly (no typecast);
        # - MING_SDPA_COL: ring SDPA on 10x10 cores with the K/V gather on the last core column (was 11x9 + a row);
        # - ring SDPA chunks q 160 / k 384 (MING_Q_CHUNK / MING_K_CHUNK; was 128 / 512).
        def flag(name: str) -> bool:
            return os.environ.get(name, "1") == "1"

        self.use_agmm = flag("MING_AGMM")
        if flag("MING_AGMM_LINEAR"):
            for lin in (self.qkv, self.o, self.ff1, self.ff2):
                lin.agmm_on_linear = True
        self.res_fuse = flag("MING_RES_FUSE")
        self.norm_fp32_in = flag("MING_NORM_FP32_IN")
        sdpa_col = flag("MING_SDPA_COL")
        if ring:
            q_chunk_size = int(os.environ.get("MING_Q_CHUNK", q_chunk_size or 160))
            k_chunk_size = int(os.environ.get("MING_K_CHUNK", k_chunk_size or 384))
        else:
            q_chunk_size, k_chunk_size = q_chunk_size or 128, k_chunk_size or 128

        grid = mesh_device.compute_with_storage_grid_size()
        # ring SDPA keeps the last core row (or column) for the K/V all-gather
        if not ring:
            self.sdpa_worker_grid = (grid.x, grid.y)
        elif sdpa_col:
            self.sdpa_worker_grid = (grid.x - 1, grid.y)
        else:
            self.sdpa_worker_grid = (grid.x, grid.y - 1)
        self.sdpa_ccl_col = ring and sdpa_col
        self.q_chunk_size = q_chunk_size
        self.k_chunk_size = k_chunk_size
        self._sdpa_program_configs = {}
        # the SDPA precision applies to the ring SDPA (noise refiner, main layers); the context refiner's plain SDPA
        # runs once per image and keeps the lossless setting
        lossless = MingPrecision()
        sdpa_p = precision if ring else lossless
        self.sdpa_compute_kernel_config = _ckc(mesh_device, sdpa_p.sdpa, sdpa_p.sdpa_fp32_acc, False)
        self.matmul_compute_kernel_config = _ckc(mesh_device, precision.matmul, precision.matmul_fp32_acc)
        self.sdpa_input_dtype = precision.sdpa_input_dtype
        self.sdpa_exp_approx = ring and precision.sdpa_exp_approx
        self.adaln_compute_kernel_config = _ckc(mesh_device, ttnn.MathFidelity.HiFi4)
        self.residual_fp32 = precision.residual_fp32

        self.rope_trans_mat = tensor_utils.bf16_tensor(get_rot_transformation_mat(), device=mesh_device)
        self.empty_joint = tensor_utils.bf16_tensor(
            torch.zeros(1, self.n_local_heads, 0, self.head_dim), device=mesh_device
        )
        self.empty_joint_lowp = (
            ttnn.typecast(self.empty_joint, self.sdpa_input_dtype) if ring and self.sdpa_input_dtype is not None else None
        )

    # ------------------------------------------------------------------------------------------------------
    # weights
    # ------------------------------------------------------------------------------------------------------

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        attn = pop_substate(state, "attention")
        if "to_q.weight" in attn:
            state["qkv.weight"] = self._merge_qkv(attn["to_q.weight"], attn["to_k.weight"], attn["to_v.weight"])
        if "to_out.0.weight" in attn:
            w = attn["to_out.0.weight"]  # [dim, inner]
            if self.padding_config is not None:
                w = pad_weight_tensor(w, self.padding_config, pad_input_dim=False, pad_output_dim=True)
            state["o.weight"] = w
        for n in ("norm_q", "norm_k"):
            if f"{n}.weight" in attn:
                state[f"{n}.weight"] = attn[f"{n}.weight"].repeat(self.padded_heads)

        ff = pop_substate(state, "feed_forward")
        if "w1.weight" in ff:
            # ColParallelLinear swiglu: [up | gate], out = up * silu(gate); Ming: w2(silu(w1 x) * w3 x)
            state["ff1.weight"] = torch.cat([ff["w3.weight"], ff["w1.weight"]], dim=0)
        if "w2.weight" in ff:
            state["ff2.weight"] = ff["w2.weight"]

        rename_substate(state, "adaLN_modulation.0", "adaln_modulation")
        if self.modulation and self.tp_factor > 1 and "adaln_modulation.weight" in state:
            # device-outer / branch-inner so chunk(4) of each device's slice gives its shard of each branch
            n, hs = self.tp_factor, self.dim
            w = state["adaln_modulation.weight"]
            state["adaln_modulation.weight"] = w.reshape(4, n, hs // n, -1).permute(1, 0, 2, 3).reshape(4 * hs, -1)
            b = state["adaln_modulation.bias"]
            state["adaln_modulation.bias"] = b.reshape(4, n, hs // n).permute(1, 0, 2).reshape(4 * hs)

    def _merge_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """[3 * padded_inner, dim] laid out so device d's output slice is [q_d | k_d | v_d] (its local heads)."""
        hidden = q.shape[1]

        def shape(w):
            w = w.T
            if self.padding_config is not None:
                w = pad_weight_tensor(w, self.padding_config, pad_output_dim=True)
            return w.reshape(hidden, self.tp_factor, self.n_local_heads, self.head_dim)

        qkv = torch.cat([shape(q), shape(k), shape(v)], dim=2)
        return qkv.reshape(hidden, 3 * self.padded_heads * self.head_dim).T

    # ------------------------------------------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------------------------------------------

    def _gather_tp(self, t: ttnn.Tensor) -> ttnn.Tensor:
        if self.tp_factor <= 1:
            return t
        return self.ccl_manager.all_gather_persistent_buffer(t, dim=2, mesh_axis=self.tp_axis, use_hyperparams=True)

    @staticmethod
    def _norm(norm, x: ttnn.Tensor, dynamic_weight: ttnn.Tensor | None = None, dtype=None) -> ttnn.Tensor:
        return ttnn.squeeze(norm(ttnn.unsqueeze(x, 0), dynamic_weight=dynamic_weight, dtype=dtype), 0)

    def _norm_in(self, norm, x: ttnn.Tensor, scale: ttnn.Tensor | None) -> ttnn.Tensor:
        """Pre-norm of the residual stream (bf16 out). MING_NORM_FP32_IN: the norm reads the fp32 stream itself."""
        if self.norm_fp32_in:
            return self._norm(norm, x, scale, dtype=ttnn.bfloat16)
        return self._norm(norm, self._bf16(x), scale)

    def _post_norm_residual(self, norm, x: ttnn.Tensor, gate: ttnn.Tensor | None, h: ttnn.Tensor) -> ttnn.Tensor:
        """x + gate * norm(h). MING_RES_FUSE: the gate is folded into the norm's weight and the norm writes the
        residual dtype, leaving one add (no typecasts, no multiply)."""
        if self.res_fuse:
            return ttnn.add(x, self._norm(norm, h, gate, dtype=x.dtype))
        return self._residual(x, gate, self._norm(norm, h))

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        adaln_input: ttnn.Tensor | None = None,
        logical_n: int | None = None,
        attn_bias: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """x [1, N / sp (ring) or N, dim / tp]; cos/sin [1, 1, N / sp or N, head_dim]; adaln_input [1, 1, 256]."""
        if self.modulation:
            mod = self.adaln_modulation(adaln_input, compute_kernel_config=self.adaln_compute_kernel_config)
            scale_msa, gate_msa, scale_mlp, gate_mlp = ttnn.chunk(mod, 4, -1)
            gate_msa = ttnn.tanh(gate_msa, fast_and_approximate_mode=False)
            gate_mlp = ttnn.tanh(gate_mlp, fast_and_approximate_mode=False)
            scale_msa = ttnn.add(scale_msa, 1.0)
            scale_mlp = ttnn.add(scale_mlp, 1.0)
        else:
            scale_msa = scale_mlp = gate_msa = gate_mlp = None

        h = self._norm_in(self.attention_norm1, x, scale_msa)
        h = self._attention(h, cos=cos, sin=sin, logical_n=logical_n, attn_bias=attn_bias)
        x = self._post_norm_residual(self.attention_norm2, x, gate_msa, h)

        h = self._norm_in(self.ffn_norm1, x, scale_mlp)
        h = self._tp_linear(self.ff1, h)
        h = self._row_linear(self.ff2, h) if self.ff2_row != "0" else self._tp_linear(self.ff2, h)
        return self._post_norm_residual(self.ffn_norm2, x, gate_mlp, h)

    def _uses_fused_mmrs(self) -> bool:
        return (
            self.ff2_row != "0"
            and self.ccl_manager.topology == ttnn.Topology.Ring
            and flag_on("MING_FF2_FUSED")
        )

    def prepare_rows(self, rows: int) -> None:
        """Host-side setup for a local sequence length (rows per device), to be called before any forward that
        may be trace-captured: uploads the identity addcmul operands (zeros [1, 1, rows, dim / tp], ones
        [1, 1, 1, dim / tp]) of the fused ff2 matmul + reduce-scatter. No-op off that path."""
        if not self._uses_fused_mmrs():
            return
        if not hasattr(self, "_mmrs_identity"):
            self._mmrs_identity = {}
        if rows in self._mmrs_identity:
            return
        width = self.dim // self.tp_factor
        self._mmrs_identity[rows] = (
            tensor_utils.from_torch(torch.zeros(1, 1, rows, width), device=self.mesh_device),
            tensor_utils.from_torch(torch.ones(1, 1, 1, width), device=self.mesh_device),
        )

    def _row_linear(self, linear: RowParallelLinear, h: ttnn.Tensor) -> ttnn.Tensor:
        """Row-parallel linear of the column-sharded h, reduce-scattered to the residual's hidden shard. On Ring one
        fused matmul + strided reduce-scatter (MING_FF2_FUSED); its required addcmul epilogue is the identity
        0 + 1 * out (a post-norm follows, so the gated residual cannot fold in), whose operands prepare_rows()
        uploads ahead of time. On Linear matmul + reduce-scatter."""
        if self._uses_fused_mmrs():
            rows = h.shape[-2]
            if rows not in getattr(self, "_mmrs_identity", {}):
                # standalone block use (tests); the model prepares every length in prepare_geometry()
                self.prepare_rows(rows)
            zero, one = self._mmrs_identity[rows]
            return linear.forward_fused_addcmul(h, zero, one, compute_kernel_config=self.matmul_compute_kernel_config)
        return linear(h, compute_kernel_config=self.matmul_compute_kernel_config)

    def _bf16(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.typecast(x, ttnn.bfloat16) if x.dtype != ttnn.bfloat16 else x

    def _residual(self, x: ttnn.Tensor, gate: ttnn.Tensor | None, h: ttnn.Tensor) -> ttnn.Tensor:
        """x + gate * h (x + h unmodulated); in fp32 when x is fp32."""
        if x.dtype == ttnn.float32:
            h = ttnn.typecast(h, ttnn.float32)
            if gate is not None:
                h = ttnn.multiply(h, ttnn.typecast(gate, ttnn.float32))
            return ttnn.add(x, h)
        return ttnn.addcmul(x, gate, h, value=1.0) if gate is not None else ttnn.add(x, h)

    def _sdpa_program_config(self, local_len: int) -> ttnn.SDPAProgramConfig:
        """q/k chunks of the block's config, shrunk to 128 for short local sequences (small test sizes)."""
        qc = self.q_chunk_size if local_len >= self.q_chunk_size else 32
        kc = self.k_chunk_size if local_len >= self.k_chunk_size else 128
        key = (qc, kc)
        if key not in self._sdpa_program_configs:
            self._sdpa_program_configs[key] = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.sdpa_worker_grid,
                q_chunk_size=qc,
                k_chunk_size=kc,
                exp_approx_mode=self.sdpa_exp_approx,
                min_blocked_pack_tiles=2,
            )
        return self._sdpa_program_configs[key]

    def _attention(self, x, *, cos, sin, logical_n, attn_bias) -> ttnn.Tensor:
        q, k, v = self._tp_linear(self.qkv, x)
        q, k, v = (ttnn.unsqueeze(t, 0) for t in (q, k, v))
        rope = dict(num_heads_per_device=self.n_local_heads, rope_cos=cos, rope_sin=sin, trans_mat=self.rope_trans_mat)
        # low precision (ring SDPA only): the QK-norm writes Q/K in sdpa_input_dtype, V is cast to it
        in_dt = self.sdpa_input_dtype if self.ring else None
        q = self.norm_q(q, per_head_norm=True, dtype=in_dt, **rope)
        k = self.norm_k(k, per_head_norm=True, dtype=in_dt, **rope)
        v, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            v, num_heads=self.n_local_heads, num_kv_heads=0, transpose_k_heads=False
        )

        if self.ring:
            joint = self.empty_joint
            if in_dt is not None:
                v = ttnn.typecast(v, in_dt) if v.dtype != in_dt else v
                joint = self.empty_joint_lowp
            out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
                q,
                k,
                v,
                joint,
                joint,
                joint,
                persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, self.sp_axis, dtype=k.dtype),
                persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, self.sp_axis, dtype=v.dtype),
                joint_strategy="rear",
                logical_n=logical_n,
                program_config=self._sdpa_program_config(q.shape[2]),
                compute_kernel_config=self.sdpa_compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(self.sp_axis),
                num_links=self.ccl_manager.num_links,
                cluster_axis=self.sp_axis,
                mesh_device=self.mesh_device,
                topology=self.ccl_manager.topology,
                subdevice_id=self.ccl_manager.ccl_sub_device_id,
                ccl_core_grid_offset=(self.sdpa_worker_grid[0], 0) if self.sdpa_ccl_col else (0, self.sdpa_worker_grid[1]),
                **(dict(use_column_major_ccl=True) if self.sdpa_ccl_col else {}),
            )
        else:
            out = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                is_causal=False,
                program_config=self._sdpa_program_config(q.shape[2]),
                compute_kernel_config=self.sdpa_compute_kernel_config,
            )

        if out.dtype != ttnn.bfloat16:  # low-precision SDPA inputs: the block continues in bf16
            out = ttnn.typecast(out, ttnn.bfloat16)
        out = ttnn.transformer.concatenate_heads(out)
        return self._tp_linear(self.o, out)

    def _agmm_config(self, linear: ColParallelLinear) -> dict:
        """MING_AGMM_CFG="qkv=m,k,n,sh,sw;ff1=..." (experiment): a frozen AGMM blocking per linear on the default
        transposed worker grid, else {} (the shape tables / rules)."""
        spec = os.environ.get("MING_AGMM_CFG", "")
        name = {id(self.qkv): "qkv", id(self.o): "o", id(self.ff1): "ff1", id(self.ff2): "ff2"}.get(id(linear))
        for item in spec.split(";"):
            key, _, vals = item.partition("=")
            if key.strip() == name and vals:
                m, k, n, sh, sw = (int(v) for v in vals.replace("|", ",").split(","))
                full = self.mesh_device.compute_with_storage_grid_size()
                grid = agmm_worker_grid(full, True, self.ccl_manager.num_links)
                cfg = ttnn.MinimalMatmulConfig(
                    M_block_size=m, K_block_size=k, N_block_size=n, subblock_h=sh, subblock_w=sw,
                    compute_with_storage_grid_size=grid,
                )  # fmt: skip
                return dict(matmul_config=cfg, num_workers_per_link=math.ceil(grid.x / self.ccl_manager.num_links))
        return {}

    def _tp_linear(self, linear: ColParallelLinear, x: ttnn.Tensor):
        """Column-parallel linear of the TP-sharded x: all-gather then matmul, or the fused all-gather-matmul."""
        if self.use_agmm and self.tp_factor > 1:
            return linear(
                x,
                compute_kernel_config=self.matmul_compute_kernel_config,
                parallel_config=self.parallel_config,
                **self._agmm_config(linear),
            )
        return linear(self._gather_tp(x), compute_kernel_config=self.matmul_compute_kernel_config)


class _FinalLayer(Module):
    """linear(LayerNorm(x) * (1 + adaLN(silu(c)))), replicated (run on the TP-gathered stream)."""

    def __init__(self, dim: int, out_channels: int, *, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        self.norm_final = LayerNorm(dim, norm_eps=1e-6, norm_elementwise_affine=False, mesh_device=mesh_device)
        self.linear = Linear(dim, out_channels, bias=True, mesh_device=mesh_device)
        self.adaln = Linear(ADALN_EMBED_DIM, dim, bias=True, mesh_device=mesh_device)
        self.ckc = _ckc(mesh_device, ttnn.MathFidelity.HiFi4)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "adaLN_modulation.1", "adaln")

    def forward(self, x: ttnn.Tensor, c: ttnn.Tensor) -> ttnn.Tensor:
        scale = ttnn.add(self.adaln(ttnn.silu(c), compute_kernel_config=self.ckc), 1.0)
        return self.linear(ttnn.multiply(self.norm_final(x), scale), compute_kernel_config=self.ckc)


@dataclass
class MingCaption:
    """Per-image caption state (timestep independent): refined caption rows for the unified sequence."""

    unified_rows: ttnn.Tensor  # [1, padded_len - image_len, dim / tp], replicated on SP
    caption_len: int  # valid caption tokens (256 + L_text)


class MingImageTransformer(Module):
    def __init__(
        self,
        *,
        dim: int = 3840,
        num_heads: int = 30,
        num_layers: int = 30,
        num_refiner_layers: int = 2,
        in_channels: int = 16,
        patch_size: int = 2,
        cap_feat_dim: int = 2560,
        norm_eps: float = 1e-5,
        axes_dims: tuple[int, ...] = (32, 48, 48),
        axes_lens: tuple[int, ...] = (20480, 512, 512),
        rope_theta: float = 256.0,
        t_scale: float = 1000.0,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        precision: MingPrecision = MingPrecision(),
    ) -> None:
        super().__init__()
        self.dim = dim
        self.head_dim = dim // num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.axes_dims = tuple(axes_dims)
        self.axes_lens = tuple(axes_lens)
        self.rope_theta = rope_theta
        self.t_scale = t_scale
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config
        self.tp_factor = parallel_config.tensor_parallel.factor
        self.tp_axis = parallel_config.tensor_parallel.mesh_axis
        self.sp_factor = parallel_config.sequence_parallel.factor
        self.sp_axis = parallel_config.sequence_parallel.mesh_axis

        padding_config = (
            PaddingConfig.from_tensor_parallel_factor(num_heads, self.head_dim, self.tp_factor)
            if num_heads % self.tp_factor
            else None
        )
        tp = dict(mesh_device=mesh_device, mesh_axis=self.tp_axis, ccl_manager=ccl_manager)
        ffn_dim = int(dim / 3 * 8)

        self.t_linear1 = Linear(ADALN_EMBED_DIM, 1024, bias=True, mesh_device=mesh_device)
        self.t_linear2 = Linear(1024, ADALN_EMBED_DIM, bias=True, mesh_device=mesh_device)
        self.x_embedder = ColParallelLinear(patch_size * patch_size * in_channels, dim, bias=True, **tp)
        self.cap_norm = RMSNorm(cap_feat_dim, norm_eps=norm_eps, bias=False, mesh_device=mesh_device)
        self.cap_linear = ColParallelLinear(cap_feat_dim, dim, bias=True, **tp)

        def block(modulation: bool, ring: bool) -> MingImageTransformerBlock:
            return MingImageTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                norm_eps=norm_eps,
                modulation=modulation,
                ring=ring,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                parallel_config=parallel_config,
                padding_config=padding_config,
                precision=precision,
            )

        self.noise_refiner = ModuleList(block(True, True) for _ in range(num_refiner_layers))
        self.context_refiner = ModuleList(block(False, False) for _ in range(num_refiner_layers))
        self.layers = ModuleList(block(True, True) for _ in range(num_layers))
        self.final_layer = _FinalLayer(dim, patch_size * patch_size * in_channels, mesh_device=mesh_device)
        self.ckc = _ckc(mesh_device, ttnn.MathFidelity.HiFi4)
        self.residual_dtype = ttnn.float32 if precision.residual_fp32 else ttnn.bfloat16

    @classmethod
    def from_config(cls, config: dict, **kwargs) -> MingImageTransformer:
        assert config.get("alignment_padding_mode") == "zero_masked", config.get("alignment_padding_mode")
        assert list(config["all_patch_size"]) == [2] and list(config["all_f_patch_size"]) == [1]
        assert config["n_kv_heads"] == config["n_heads"] and config["qk_norm"]
        return cls(
            dim=config["dim"],
            num_heads=config["n_heads"],
            num_layers=config["n_layers"],
            num_refiner_layers=config["n_refiner_layers"],
            in_channels=config["in_channels"],
            cap_feat_dim=config["cap_feat_dim"],
            norm_eps=config["norm_eps"],
            axes_dims=tuple(config["axes_dims"]),
            axes_lens=tuple(config["axes_lens"]),
            rope_theta=config["rope_theta"],
            t_scale=config["t_scale"],
            **kwargs,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "all_x_embedder.2-1", "x_embedder")
        rename_substate(state, "all_final_layer.2-1", "final_layer")
        rename_substate(state, "cap_embedder.0", "cap_norm")
        rename_substate(state, "cap_embedder.1", "cap_linear")
        rename_substate(state, "t_embedder.mlp.0", "t_linear1")
        rename_substate(state, "t_embedder.mlp.2", "t_linear2")

    # ------------------------------------------------------------------------------------------------------
    # host-side inputs
    # ------------------------------------------------------------------------------------------------------

    def timestep_frequencies(self, timestep: torch.Tensor) -> torch.Tensor:
        """[1, 256] sinusoid of t * t_scale ([cos, sin], fp32 as in the reference), cast to bf16 there."""
        t = timestep.float().reshape(-1) * self.t_scale
        half = ADALN_EMBED_DIM // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
        args = t[:, None] * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def rope(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """cos, sin [n, head_dim] (interleaved pairs) for position ids [n, 3], as the reference RopeEmbedder."""
        parts = []
        for i, (d, e) in enumerate(zip(self.axes_dims, self.axes_lens, strict=True)):
            freqs = 1.0 / (self.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
            table = torch.outer(torch.arange(e, dtype=torch.float64), freqs).float()
            parts.append(table[ids[:, i].long()])
        angles = torch.cat(parts, dim=-1)  # [n, head_dim / 2]
        return torch.cos(angles).repeat_interleave(2, -1), torch.sin(angles).repeat_interleave(2, -1)

    @staticmethod
    def caption_lengths(text_len: int, num_query_tokens: int = 256) -> tuple[int, int]:
        caption_len = num_query_tokens + text_len
        return caption_len, -(-caption_len // SEQ_MULTI_OF) * SEQ_MULTI_OF

    def position_ids(self, caption_padded_len: int, grid_h: int, grid_w: int) -> tuple[torch.Tensor, torch.Tensor]:
        cap = torch.zeros(caption_padded_len, 3, dtype=torch.int64)
        cap[:, 0] = torch.arange(1, caption_padded_len + 1)
        hh, ww = torch.meshgrid(torch.arange(grid_h), torch.arange(grid_w), indexing="ij")
        img = torch.stack([torch.full_like(hh, caption_padded_len + 1), hh, ww], dim=-1).reshape(-1, 3)
        return img, cap

    def patchify(self, latents: torch.Tensor) -> torch.Tensor:
        """[1, C, H, W] -> [1, (H/2)(W/2), 4C], order (ph pw c) as the reference (F = 1)."""
        b, c, h, w = latents.shape
        p = self.patch_size
        x = latents.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(b, (h // p) * (w // p), p * p * c)

    def unpatchify(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """[1, (H/2)(W/2), 4C] -> [1, C, H, W]."""
        p, c = self.patch_size, self.in_channels
        x = x.reshape(1, h // p, w // p, p, p, c).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(1, c, h, w)

    def _seq_sharded(self, t: torch.Tensor) -> ttnn.Tensor:
        return tensor_utils.from_torch(t, device=self.mesh_device, mesh_axes=[None, None, self.sp_axis, None])

    def prepare_geometry(self, *, latent_h: int, latent_w: int, text_len: int, caption_bucket: int | None = None) -> dict:
        """Per-resolution / caption-length device constants: RoPE tables, caption bias, lengths.

        `caption_bucket` (a multiple of 32): the caption rows on device are the caption length rounded up to it
        instead of to 32 (`caption_rows`), and the main layers' logical length is a device tensor (`logical_n`), so
        every caption length in a bucket has the same shapes: one compiled program set and one captured trace. The
        extra rows are padding the model never sees: they are masked keys (context-refiner bias, ring SDPA logical
        length), their query rows are dropped, and the RoPE positions stay the reference's (caption padded to 32,
        image tokens at caption_padded + 1)."""
        p = self.patch_size
        gh, gw = latent_h // p, latent_w // p
        image_len = gh * gw
        caption_len, caption_padded = self.caption_lengths(text_len)
        caption_rows = caption_padded
        if caption_bucket is not None:
            assert caption_bucket % SEQ_MULTI_OF == 0, caption_bucket
            caption_rows = -(-caption_len // caption_bucket) * caption_bucket
        assert image_len % (ttnn.TILE_SIZE * self.sp_factor) == 0, image_len
        unified_padded = unified_padded_length(image_len + (caption_len if caption_bucket is None else caption_rows),
                                               self.sp_factor)
        img_ids, cap_ids = self.position_ids(caption_padded, gh, gw)
        if caption_rows > caption_padded:  # padding rows: positions continue (masked, any value works)
            extra = torch.zeros(caption_rows - caption_padded, 3, dtype=torch.int64)
            extra[:, 0] = torch.arange(caption_padded + 1, caption_rows + 1)
            cap_ids = torch.cat([cap_ids, extra])
        img_cos, img_sin = self.rope(img_ids)
        cap_cos, cap_sin = self.rope(cap_ids)
        pad = unified_padded - image_len - caption_rows
        uni_cos = torch.nn.functional.pad(torch.cat([img_cos, cap_cos]), (0, 0, 0, max(pad, 0)))[:unified_padded]
        uni_sin = torch.nn.functional.pad(torch.cat([img_sin, cap_sin]), (0, 0, 0, max(pad, 0)))[:unified_padded]
        rep = dict(device=self.mesh_device)
        # per-block device constants for these lengths, uploaded here (host side, never inside a trace capture)
        for blocks, rows in (
            (self.noise_refiner, image_len // self.sp_factor),
            (self.context_refiner, caption_rows),
            (self.layers, unified_padded // self.sp_factor),
        ):
            for blk in blocks:
                blk.prepare_rows(rows)
        return dict(
            image_len=image_len,
            caption_len=caption_len,
            caption_padded=caption_padded,
            caption_rows=caption_rows,
            unified_padded=unified_padded,
            grid=(gh, gw),
            image_rope=tuple(self._seq_sharded(t[None, None]) for t in (img_cos, img_sin)),
            caption_rope=tuple(tensor_utils.from_torch(t[None, None], **rep) for t in (cap_cos, cap_sin)),
            unified_rope=tuple(self._seq_sharded(t[None, None]) for t in (uni_cos, uni_sin)),
            caption_bias=tensor_utils.from_torch(key_padding_bias_torch(caption_len, caption_rows), **rep),
            logical_n=(
                tensor_utils.logical_length_tensor(image_len + caption_len, device=self.mesh_device)
                if caption_bucket is not None
                else None
            ),
        )

    # ------------------------------------------------------------------------------------------------------
    # device forward
    # ------------------------------------------------------------------------------------------------------

    def _fracture(self, t: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.mesh_partition(t, dim=-1, cluster_axis=self.tp_axis) if self.tp_factor > 1 else t

    def _gather_tp(self, t: ttnn.Tensor) -> ttnn.Tensor:
        if self.tp_factor <= 1:
            return t
        return self.ccl_manager.all_gather_persistent_buffer(t, dim=2, mesh_axis=self.tp_axis, use_hyperparams=True)

    def embed_caption(self, cap_feats: torch.Tensor, cap_feats_2: torch.Tensor, geometry: dict) -> ttnn.Tensor:
        """Context-refiner input [1, caption_padded, dim / tp] (replicated on SP): [cap_embedder(connector
        features) ; direct-VLM features ; zero padding]. cap_feats [1, 256, 2560], cap_feats_2 [1, L_text, dim]."""
        c = tensor_utils.from_torch(cap_feats, device=self.mesh_device)
        c = self.cap_linear(self.cap_norm(c, compute_kernel_config=self.ckc), compute_kernel_config=self.ckc)
        c = tensor_utils.to_torch(c, mesh_axes=[None, None, self.tp_axis])  # [1, 256, dim]
        cap = torch.cat([c.float(), cap_feats_2.float()], dim=1)
        assert cap.shape[1] == geometry["caption_len"], (cap.shape, geometry["caption_len"])
        cap = torch.nn.functional.pad(cap, (0, 0, 0, geometry["caption_rows"] - cap.shape[1]))
        return tensor_utils.from_torch(cap, device=self.mesh_device, mesh_axes=[None, None, self.tp_axis])

    def prepare_caption(self, cap_feats: torch.Tensor, cap_feats_2: torch.Tensor, geometry: dict) -> MingCaption:
        """Caption embedding + context refiner (once per image) -> rows appended to the image in the unified
        sequence, padded to `unified_padded - image_len` rows."""
        cap = self._residual_dtype(self.embed_caption(cap_feats, cap_feats_2, geometry))
        cap = self.run_context_refiner(cap, geometry)
        rows = geometry["unified_padded"] - geometry["image_len"]
        if rows > geometry["caption_rows"]:
            cap = ttnn.pad(cap, [(0, 0), (0, rows - geometry["caption_rows"]), (0, 0)], 0.0)
        elif rows < geometry["caption_rows"]:
            cap = ttnn.slice(cap, [0, 0, 0], [1, rows, cap.shape[-1]])
        return MingCaption(unified_rows=cap, caption_len=geometry["caption_len"])

    def run_context_refiner(self, cap: ttnn.Tensor, geometry: dict) -> ttnn.Tensor:
        cos, sin = geometry["caption_rope"]
        for blk in self.context_refiner:
            cap = blk(cap, cos=cos, sin=sin, attn_bias=geometry["caption_bias"])
        return cap

    def _residual_dtype(self, t: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.typecast(t, self.residual_dtype) if t.dtype != self.residual_dtype else t

    def embed_image(self, x_patches: ttnn.Tensor) -> ttnn.Tensor:
        """[1, image_len / sp, 64] -> residual stream [1, image_len / sp, dim / tp]."""
        return self._residual_dtype(self.x_embedder(x_patches, compute_kernel_config=self.ckc))

    def time_embed(self, t_freq: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, 256] -> adaln_input [1, 1, 256] (t_embedder MLP)."""
        h = ttnn.silu(self.t_linear1(t_freq, compute_kernel_config=self.ckc))
        return self.t_linear2(h, compute_kernel_config=self.ckc)

    def run_noise_refiner(self, x: ttnn.Tensor, adaln: ttnn.Tensor, geometry: dict) -> ttnn.Tensor:
        cos, sin = geometry["image_rope"]
        for blk in self.noise_refiner:
            x = blk(x, cos=cos, sin=sin, adaln_input=adaln, logical_n=geometry["image_len"])
        return x

    def unify(self, x: ttnn.Tensor, caption: MingCaption) -> ttnn.Tensor:
        """[1, image_len / sp, dim / tp] image rows + caption rows -> [1, unified_padded / sp, dim / tp]."""
        x = self.ccl_manager.all_gather(x, dim=1, mesh_axis=self.sp_axis, use_hyperparams=False)
        x = ttnn.reshape(x, [1, x.shape[-2], x.shape[-1]])
        u = ttnn.concat([x, caption.unified_rows], dim=1)
        ttnn.deallocate(x)
        return ttnn.mesh_partition(u, dim=1, cluster_axis=self.sp_axis) if self.sp_factor > 1 else u

    def run_layers(self, u, adaln, geometry, caption: MingCaption, start: int = 0, end: int | None = None):
        cos, sin = geometry["unified_rope"]
        logical_n = geometry.get("logical_n")  # device tensor with caption buckets
        if logical_n is None:
            logical_n = geometry["image_len"] + caption.caption_len
        for blk in self.layers[start:end]:
            u = blk(u, cos=cos, sin=sin, adaln_input=adaln, logical_n=logical_n)
        return u

    def epilogue(self, u: ttnn.Tensor, adaln: ttnn.Tensor) -> ttnn.Tensor:
        if u.dtype != ttnn.bfloat16:
            u = ttnn.typecast(u, ttnn.bfloat16)
        return self.final_layer(self._gather_tp(u), adaln)

    def forward(self, x_patches: ttnn.Tensor, t_freq: ttnn.Tensor, caption: MingCaption, geometry: dict) -> ttnn.Tensor:
        """x_patches [1, image_len / sp, 64] (SP-sharded), t_freq [1, 1, 256] -> [1, unified_padded / sp, 64]
        (SP-sharded; rows < image_len are the image tokens' patch velocities, before the pipeline's negation)."""
        adaln = self.time_embed(t_freq)
        x = self.embed_image(x_patches)
        x = self.run_noise_refiner(x, adaln, geometry)
        u = self.unify(x, caption)
        u = self.run_layers(u, adaln, geometry, caption)
        return self.epilogue(u, adaln)

    def velocity(
        self,
        latents: ttnn.Tensor,
        t_freq: ttnn.Tensor,
        caption_rows: ttnn.Tensor,
        image_cos: ttnn.Tensor,
        image_sin: ttnn.Tensor,
        unified_cos: ttnn.Tensor,
        unified_sin: ttnn.Tensor,
        logical_n: ttnn.Tensor | int,
        *,
        image_len: int,
    ) -> ttnn.Tensor:
        """One denoising forward on device-resident latents (traceable: tensors and ints only).

        latents [1, image_len, 64] fp32 patchified, replicated -> model output rows [1, image_len, 64] bf16,
        replicated (before the pipeline's negation). The latents are cast to bf16 for the transformer as in the
        reference; the caller keeps them in fp32 for the Euler step. `logical_n`: the main layers' valid length
        image_len + caption_len, an int or (caption buckets) the geometry's device tensor."""
        x = ttnn.mesh_partition(latents, dim=1, cluster_axis=self.sp_axis) if self.sp_factor > 1 else latents
        x = ttnn.typecast(x, ttnn.bfloat16)
        geometry = dict(image_len=image_len, image_rope=(image_cos, image_sin), unified_rope=(unified_cos, unified_sin))
        if isinstance(logical_n, int):
            caption = MingCaption(unified_rows=caption_rows, caption_len=logical_n - image_len)
        else:
            caption, geometry["logical_n"] = MingCaption(unified_rows=caption_rows, caption_len=-1), logical_n
        out = self.forward(x, t_freq, caption, geometry)
        out = self.ccl_manager.all_gather(out, dim=1, mesh_axis=self.sp_axis, use_hyperparams=False)
        out = ttnn.reshape(out, [1, out.shape[-2], out.shape[-1]])
        return ttnn.slice(out, [0, 0, 0], [1, image_len, out.shape[-1]])

    # ------------------------------------------------------------------------------------------------------
    # host convenience
    # ------------------------------------------------------------------------------------------------------

    def upload_latents(self, latents: torch.Tensor) -> ttnn.Tensor:
        x = self.patchify(latents.float())  # [1, image_len, 64]
        return tensor_utils.from_torch(x, device=self.mesh_device, mesh_axes=[None, self.sp_axis, None])

    def upload_timestep(self, timestep: torch.Tensor) -> ttnn.Tensor:
        return tensor_utils.from_torch(self.timestep_frequencies(timestep).reshape(1, 1, -1), device=self.mesh_device)

    def download_velocity(self, out: ttnn.Tensor, geometry: dict, latent_h: int, latent_w: int) -> torch.Tensor:
        """[1, unified_padded / sp, 64] -> model output [1, C, H, W] fp32 (the reference transformer output)."""
        o = tensor_utils.to_torch(out, mesh_axes=[None, self.sp_axis, None]).float()
        return self.unpatchify(o[:, : geometry["image_len"]], latent_h, latent_w)


def load_ming_dit_state_dict(transformer_dir: str | Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """(config, bf16 state dict) of the checkpoint's `transformer/` folder (safetensors)."""
    from safetensors.torch import load_file

    folder = Path(transformer_dir)
    config = json.loads((folder / "config.json").read_text())
    state = {}
    for f in sorted(folder.glob("*.safetensors")):
        state.update(load_file(str(f)))
    return config, {k: v.to(torch.bfloat16) for k, v in state.items()}
