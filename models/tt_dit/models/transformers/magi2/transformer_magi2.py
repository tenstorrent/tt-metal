# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview DiT (SandAI-org/MAGI-2-preview @ f68a0f9, `inference/model/magi2_preview.py`): attention with sinks
and output gate, dense swiglu7 MLP, the multi-head MoE layer (`moe_magi2.py`), the 4-stream mHC residual, one
transformer layer, the pre / post adapters and the whole model. State dicts are the reference modules' own
(`load_torch_state_dict`, strict).

Mesh (see `layers_magi2.py`): rows over the sequence-parallel axis, attention heads (24 -> 6 per device) and the MoE's
12 heads (-> 3 per device) over the tensor-parallel axis. From BIG_ROWS rows per device the mHC residual is split
along the rows over the tensor-parallel axis too (each device keeps all 4 streams of a quarter of its rows); the
normalised sublayer input is gathered over TP for the column-parallel linears and the row-parallel output
reduce-scattered back along the rows.

Precision follows the reference: residual streams bf16; mHC norm, projections, Sinkhorn and the stream mixes in fp32
rounded to bf16 where the reference rounds; q / k norm and RoPE fp32, attention bf16; linears bf16 in (HiFi2), fp32
accumulate. Ring attention passes a per-layer bound of the scaled scores (from the q / k norm weights) as the op's
score_bound, which replaces the running row max; layers whose bound exceeds the op's limit keep the online softmax.
"""

from __future__ import annotations

import math
import os

import torch
from loguru import logger

import ttnn

from ....layers.module import Module, ModuleList, Parameter, release_device_cache
from ....utils import tensor
from .eltwise_kernel import patch_row_blocks
from .layer_kernels import embed_rows, gate_mul_g, gate_mul_gseg, qkv_heads_norm_rope, swiglu7
from .layers_magi2 import (
    BIG_ROWS,
    TILE,
    MagiLinear,
    matmul,
    concat_chunks,
    row_chunk_starts,
    MeshLayout,
    ModalityMasks,
    MultiModalityRMSNorm,
    PartialRope,
    deinterleave_perm,
    fourier_rope_table,
    modality_masks,
    padded_len,
    sdpa_auto_chunks_extra,
    sdpa_setup,
    sdpa_single_chunk,
    select_rows,
    text_slots,
    to_bf16,
)
from .mhc_boundary import mhc_boundary, mhc_compact, mhc_row_codes, mhc_sinkhorn
from .mhc_mix import mhc_mix, mhc_mix_norm, mhc_mix_sk
from .mhc_stats import PendingStats, coef_consts, mhc_coef, mhc_fincoef, mhc_post_stats, mhc_stats
from .moe_magi2 import CoreMultiHeadMoE, MultiHeadMoELayer, RowChunks
from .ops_magi2 import MHCSinkhorn, replicated, ring_attention_with_sink, sink_tensor

HIDDEN, HEAD_DIM, HEADS = 3072, 128, 24
MHC_STREAMS = 4
MM_LAYERS = (0, 1, 38, 39)
MOE_LAYERS = range(2, 38)
SINKHORN_CORES = 29  # cores of the pre-mix op that run the Sinkhorn normalisation beside the mix
MIX_NORM_SK_CORES = 29  # the same in the pre mix + norm op (mhc_mix_norm)
SDPA_K_CHUNK = 512
# The ring SDPA's score_bound: always up to SDPA_SCORE_BOUND_LIMIT (no exp input underflows); past it, up to the op's
# SDPA_SCORE_BOUND_MAX, when every head's sink logit is at least B - SDPA_SINK_MARGIN, which bounds what the exp's
# underflow below B - 88 can lose (N e^-(88 - margin) of the sink's weight, N the key count: < 4e-8 at 58k keys).
# Layers past both keep the online softmax.
SDPA_SCORE_BOUND_LIMIT = 40.0
SDPA_SCORE_BOUND_MAX = 80.0
SDPA_SINK_MARGIN = 60.0
TIME_CHANNELS = 64  # data proxy `time_channel_dim`: per-token sinusoidal time written over the first 64 channels
# The row-split residual's MoE layers run on fixed chunks of this many rows per SP device (MultiHeadMoELayer.
# forward_chunks): their working buffers (the experts' output is sized for every route) stay the same at any length.
MOE_CHUNK_ROWS = 2048
# The row-split embedding and PostAdapter run on row chunks of this many rows per SP device (their fp32 [rows, 12288]
# intermediates bounded at any length; once per step, about the cost of one pass).
EMBED_CHUNK_ROWS = 2048


def sdpa_score_bound(q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, head_dim: int) -> float:
    """Upper bound of |q.k| / sqrt(d) for q, k after MAGI's per-head RMSNorm (weights zero-centred, [M * d]) and RoPE.
    q = gq * qh with |qh| = sqrt(d) at most (k likewise). RoPE rotates each channel pair (c, c + h), c < h = 3 d / 8,
    which keeps the pair's norm but mixes its gains: |q_p| <= Gq_p |qh_p| with Gq_p = max(|gq_c|, |gq_c+h|) (a channel
    past the rotated ones is its own pair), so |q.k| <= sum_p Gq_p Gk_p |qh_p| |kh_p| <= max_p Gq_p Gk_p * d."""
    half = 3 * head_dim // 8

    def pair_gains(w: torch.Tensor) -> torch.Tensor:
        g = (w.float().view(-1, head_dim) + 1.0).abs()
        return torch.cat([torch.maximum(g[:, :half], g[:, half : 2 * half]), g[:, 2 * half :]], dim=1)

    prod = (pair_gains(q_norm_w).unsqueeze(1) * pair_gains(k_norm_w).unsqueeze(0)).amax()  # over modality pairs
    return float(prod) * head_dim**0.5


def sdpa_rounded_bound(bound: float) -> float:
    """The op's score_bound for a computed bound: 2 % + 0.25 margin for bf16 q / k / RoPE rounding, rounded up to 1/8."""
    return math.ceil((bound * 1.02 + 0.25) * 8) / 8


def _segments(rows: int, logical_n) -> list[tuple[int, int, int]]:
    """logical_n: one sequence's token count (an int or a device tensor), or (first row, end row, token count) per
    sequence when several sequences (CFG cond and uncond) share the rows; they never attend to each other."""
    return list(logical_n) if isinstance(logical_n, (list, tuple)) else [(0, rows, logical_n)]


class PreviewAttention(Module):
    """`Attention`: pre-norm, q / k / v and per-head gate projections, per-head q / k RMSNorm (fp32), RoPE on dims
    0-95, full non-causal ring attention with one sink logit per head, out * sigmoid(gate), output projection.
    `forward` takes the pre-normed input (`pre_norm.fused`, applied by PreviewLayer)."""

    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.local_heads = HEADS // layout.tp
        dev = layout.mesh_device
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=dev)
        self.linear_qkv = MagiLinear(HIDDEN, 3 * HIDDEN, layout=layout, mode="col", num_modality=num_modality,
                                     segments=[HIDDEN] * 3)  # fmt: skip
        self.linear_g = MagiLinear(HIDDEN, HEADS, layout=layout, mode="col", num_modality=num_modality)
        self.linear_proj = MagiLinear(HIDDEN, HIDDEN, layout=layout, mode="row", num_modality=num_modality)
        self.q_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        self.k_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        self.scale = HEAD_DIM**-0.5
        self.sink = None
        self.score_bound: float | None = None  # this layer's SDPA score bound (None: the online softmax)
        self._bound_known = False
        self.sdpa_compute = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
        )
        self.single_k_chunk = 0  # low precision: one Q chunk per core where possible, with this K chunk
        self.kv_bf8 = False  # low precision: K / V in bfloat8_b
        self.matmul_row_sums = False  # low precision: the softmax row sums on the math thread (score bound only)
        self.accumulate_in_place = True  # score bound: each K chunk's P@V L1-accumulated onto the running output
        self._sdpa_configs: dict[int, tuple] = {}  # local rows -> (program config, ccl offset)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        sinks = state.pop("sinks", None)
        if sinks is None:
            return
        self.sink = sink_tensor(sinks.float().view(-1), self.scale, self.layout.mesh_device, self.layout.tp_axis)
        qw, kw = state.get("q_norm.weight"), state.get("k_norm.weight")  # still here for the children
        if qw is not None and kw is not None:
            self._set_score_bound(sdpa_score_bound(qw, kw, HEAD_DIM), self._sink_min())

    def _sink_min(self) -> float:
        """The smallest sink logit over every head, as the kernel sees it (the bf16 sink / scale times scale). A host
        read of every device's shard: call outside a trace."""
        return min(ttnn.to_torch(t).float().min().item() for t in ttnn.get_device_tensors(self.sink)) * self.scale

    def _set_score_bound(self, bound: float, sink_min: float) -> None:
        b = sdpa_rounded_bound(bound)
        ok = b <= SDPA_SCORE_BOUND_LIMIT or b <= min(SDPA_SCORE_BOUND_MAX, sink_min + SDPA_SINK_MARGIN)
        self.score_bound = b if ok else None
        self._bound_known = True
        self._sdpa_configs = {}

    def prepare_score_bound(self) -> float | None:
        """The SDPA score bound from the loaded q / k norm parameters (1 + w, fp32; cache loads carry no norm weights
        in their state). A host read: call outside a trace."""
        if not self._bound_known:

            def host(p):
                return ttnn.to_torch(ttnn.get_device_tensors(p.data)[0]).float().reshape(-1) - 1.0

            self._set_score_bound(
                sdpa_score_bound(host(self.q_norm.weight), host(self.k_norm.weight), HEAD_DIM), self._sink_min()
            )
        return self.score_bound

    def _sdpa_config(self, rows: int):
        """(program config, ccl offset) of a ring call over `rows` local rows: the Q chunk and worker grid that
        sdpa_auto_chunks_extra picks (the reserved CCL row's cores past the all-gather's join when that cuts the
        busiest core's work), cached per row count."""
        if rows not in self._sdpa_configs:
            dev, hl = self.layout.mesh_device, self.local_heads
            g = dev.compute_with_storage_grid_size()
            ccl_cores = 2 * self.layout.ccl_manager.num_links
            extra = max(g.x - ccl_cores, 0)
            q_chunk, width, use_extra = sdpa_auto_chunks_extra(rows, hl, g.x, g.y - 1, extra)
            k_chunk = SDPA_K_CHUNK
            fixed = self.prepare_score_bound() is not None
            # One Q chunk per core where it does not add busiest-core work: K / V reach each core once. With the
            # score bound the streamed score buffer leaves L1 for it at bf16 K / V too; LP (bf8) also without.
            single_k_chunk = self.single_k_chunk or (SDPA_K_CHUNK if fixed else 0)
            if use_extra and single_k_chunk:
                cores = g.x * (g.y - 1) + extra
                per_core = math.ceil(hl * math.ceil(rows / TILE / (q_chunk // TILE)) / cores)
                qt = sdpa_single_chunk(rows, hl, cores, per_core * (q_chunk // TILE))
                if qt:
                    q_chunk, k_chunk = qt * TILE, single_k_chunk
            pc, _, offset = sdpa_setup(dev, q_chunk=q_chunk, k_chunk=k_chunk, reserve="row",
                                       worker=(width, g.y - 1) if width else None, extra=use_extra,
                                       ccl_cores=ccl_cores)  # fmt: skip
            pc.score_bound = self.score_bound
            pc.interleave_pv = fixed  # byte-identical; the exp overlaps P@V
            pc.stream_scores = fixed  # byte-identical; a few score row groups in L1 instead of the Q chunk
            pc.matmul_row_sums = fixed and self.matmul_row_sums  # LP: frees the pack thread, which bounds LoFi
            pc.accumulate_in_place = fixed and self.accumulate_in_place  # byte-identical; one add pass less per K chunk
            self._sdpa_configs[rows] = (pc, offset)
        return self._sdpa_configs[rows]

    def _ring(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, n_tokens: int) -> ttnn.Tensor:
        """Ring attention of one sequence's q / k / v [1, H, R, D] -> [1, H, R, D] bf16."""
        program_config, offset = self._sdpa_config(q.shape[2])
        return ring_attention_with_sink(
            q, k, v, self.sink, ccl_manager=self.layout.ccl_manager, sp_axis=self.layout.sp_axis, logical_n=n_tokens,
            scale=self.scale, program_config=program_config, compute_kernel_config=self.sdpa_compute,
            ccl_core_grid_offset=offset,
        )  # fmt: skip

    def _kv(self, k: ttnn.Tensor, v: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        if not self.kv_bf8:
            return k, v
        k8, v8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        return k8, v8

    def forward(self, x: ttnn.Tensor, rope: PartialRope, masks: list[ttnn.Tensor], logical_n) -> ttnn.Tensor:
        """x [1, 1, R, 3072] bf16 (pre-normed; this device's rows) -> [1, 1, R, 3072] bf16 (summed over TP)."""
        assert self.sink is not None, "load_torch_state_dict first"
        m = masks if self.num_modality > 1 else None
        hl, head_tiles = self.local_heads, HEAD_DIM // TILE
        g = self.linear_g(x, m)
        qkv = self.linear_qkv(x, m)
        segs = _segments(qkv.shape[2], logical_n)
        if m is None:
            # head split, q / k norm + RoPE and the per-sequence slices in one op; the gate read from the per-sequence
            # outputs
            assert len(segs) <= 2 and segs[0][0] == 0
            qkvs = qkv_heads_norm_rope(qkv, hl, segs[0][1], self.q_norm._weight_bcast(), self.k_norm._weight_bcast(),
                                       rope.cos, rope.sin_s, eps=self.q_norm.eps, half=rope.half)  # fmt: skip
            ttnn.deallocate(qkv)
            outs = []
            for i, (_, _, n_tokens) in enumerate(segs):
                q, k, v = qkvs[3 * i : 3 * i + 3]
                k, v = self._kv(k, v)
                outs.append(self._ring(q, k, v, n_tokens))
                for t in (q, k, v):
                    ttnn.deallocate(t)
            gated = gate_mul_gseg(outs, g, head_tiles)
            for t in outs:
                ttnn.deallocate(t)
        else:
            q_h, k_h, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=hl, num_kv_heads=hl,
                                                                 transpose_k_heads=False)  # fmt: skip
            ttnn.deallocate(qkv)
            q, k = rope.apply(self.q_norm.exact(q_h, m)), rope.apply(self.k_norm.exact(k_h, m))
            ttnn.deallocate(q_h)
            ttnn.deallocate(k_h)
            k, v = self._kv(k, v)
            r = q.shape[2]

            def part(t, a, b):
                return t if (a, b) == (0, r) else ttnn.slice(t, [0, 0, a, 0], [1, hl, b, HEAD_DIM])

            outs = [self._ring(part(q, a, b), part(k, a, b), part(v, a, b), n) for a, b, n in segs]
            out = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
            gated = gate_mul_g(ttnn.experimental.nlp_concat_heads(out), g, head_tiles)
        return to_bf16(self.layout.linear_all_reduce(self.linear_proj, gated, m))


class PreviewMLP(Module):
    """`MLP` (layers 0, 1, 38, 39): pre-norm, up/gate projection (interleaved gate / linear columns, de-interleaved at
    load), swiglu7, down projection. Intermediate 8192 split over the TP axis. `forward` takes the pre-normed input."""

    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        intermediate = 8192
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=layout.mesh_device)
        self.up_gate_proj = MagiLinear(HIDDEN, 2 * intermediate, layout=layout, mode="col", num_modality=num_modality,
                                       segments=[intermediate] * 2, out_perm=deinterleave_perm(2 * intermediate))  # fmt: skip
        self.down_proj = MagiLinear(intermediate, HIDDEN, layout=layout, mode="row", num_modality=num_modality)

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor]) -> ttnn.Tensor:
        m = masks if self.num_modality > 1 else None
        h = swiglu7(self.up_gate_proj(x, m))
        return to_bf16(self.layout.linear_all_reduce(self.down_proj, h, m))


_ROW_CODES: list = []  # (masks, codes) of the latest row masks (mhc_boundary's modality codes), a few kept


def _row_codes(masks: list) -> ttnn.Tensor:
    """mhc_row_codes(masks), made once per set of mask tensors."""
    for ms, codes in _ROW_CODES:
        if len(ms) == len(masks) and all(a is b for a, b in zip(ms, masks)):
            return codes
    codes = mhc_row_codes(masks)
    _ROW_CODES.insert(0, (list(masks), codes))
    del _ROW_CODES[4:]
    return codes


class PreviewLayer(Module):
    """`TransformerLayer` with the mHC residual: the hidden state is 4 streams of 3072 (bf16 [1, 1, R, 12288]).
    Before attention and before the MLP: RMSNorm over all 12288 (fp32), a projection to 24 numbers per row, then
    h_pre = sigmoid(a * x / sqrt(12288) + b) mixes the streams into the sublayer input; after it h_post = 2 * sigmoid(..)
    and the Sinkhorn-normalised 4x4 h_res give s'_i = sum_j h_res_ij s_j + h_post_i * out.

    The chain per sublayer: the statistics (row sum of squares and projection; made by the previous post mix where
    there is one), one op for h / h_pre, h_post / the Sinkhorn logits (mhc_coef), one op for the pre mix and the
    Sinkhorn (mhc_mix_sk), the sublayer, and the post mix, which also makes the next sublayer's statistics.
    fuse_pre_norm: the sublayer's pre-norm inside the pre-mix op (mhc_mix_norm, the norm's exact arithmetic);
    fuse_boundary (with it): post mix to the next sublayer's normed input as one op (mhc_boundary) where the
    statistics take the deferred path (one-modality mHC norm), with fuse_mm_boundary also before the multi-modality
    layers' sublayers (the projection's modality blocks selected inside it)."""

    fuse_pre_norm = True
    fuse_boundary = True
    fuse_mm_boundary = True

    def __init__(self, layout: MeshLayout, layer_idx: int):
        super().__init__()
        self.layout, self.layer_idx = layout, layer_idx
        nm = 3 if layer_idx in MM_LAYERS else 1
        dev = layout.mesh_device
        self.attention = PreviewAttention(layout, num_modality=nm)
        if layer_idx in MOE_LAYERS:
            self.mlp = MultiHeadMoELayer(layout)
        else:
            self.mlp = PreviewMLP(layout, num_modality=nm)
        n, c = MHC_STREAMS, HIDDEN
        self.mhc_norm = MultiModalityRMSNorm(n * c, num_modality=nm, mesh_device=dev)
        self.mhc_phi_fused_attn = Parameter(total_shape=[n * c, 2 * n + n * n], device=dev, dtype=ttnn.float32)
        self.mhc_phi_fused_mlp = Parameter(total_shape=[n * c, 2 * n + n * n], device=dev, dtype=ttnn.float32)
        self.matmul_scale = 1.0 / math.sqrt(n * c)
        self.sinkhorn: dict[str, MHCSinkhorn] = {}
        self.coef_consts: dict[str, ttnn.Tensor] = {}
        self._folded: dict[int, tuple] = {}
        self.next_layer: tuple = ()  # (the next PreviewLayer,) in a PreviewBlock (a tuple: not a child module)
        self._stats = None  # (s, phi, statistics of s) left by the post mix that made s
        self._fused = None  # (s, phi, normed sublayer input, h_pre | h_post, h_res, hc) left by mhc_boundary
        self.register_eviction_hook(self._release_constants)

    def _release_constants(self) -> None:
        """Frees the folded projections and the mHC constants (loading the weights makes them again)."""
        release_device_cache(self._folded)
        release_device_cache(self.coef_consts)
        self.sinkhorn.clear()

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        n = MHC_STREAMS
        if "mhc_alpha_pre_attn" not in state:
            return
        for where in ("attn", "mlp"):
            alpha = {k: float(state.pop(f"mhc_alpha_{k}_{where}")) for k in ("pre", "post", "res")}
            pre_b, post_b = state.pop(f"mhc_bias_pre_{where}"), state.pop(f"mhc_bias_post_{where}")
            sk = MHCSinkhorn(self.layout.mesh_device, alpha["res"], state.pop(f"mhc_bias_res_{where}").float(),
                             self.matmul_scale)  # fmt: skip
            self.sinkhorn[where] = sk
            # per-column scale, bias and factor of h_pre (columns 0-3) and h_post (4-7): sigmoid(h * scale + bias) *
            # factor; the Sinkhorn logits from columns 8-23
            w = 2 * n + n * n
            scale, bias, factor = torch.zeros(w), torch.zeros(w), torch.ones(w)
            scale[:n], scale[n : 2 * n] = alpha["pre"] * self.matmul_scale, alpha["post"] * self.matmul_scale
            bias[:n], bias[n : 2 * n] = pre_b.float().view(-1)[:n], post_b.float().view(-1)[:n]
            factor[n : 2 * n] = 2.0
            self.coef_consts[where] = coef_consts(self.layout.replicated, 1.0 / self.mhc_norm.dim, self.mhc_norm.eps,
                                                  scale, bias, factor, sk.scale, sk.bias_host, off=2 * n)  # fmt: skip

    def _phi_folded(self, phi: Parameter) -> ttnn.Tensor:
        """phi with the mHC norm's weight folded in, diag(1 + w_m) phi (fp32 [12288, 24]): rsqrt(mean(s^2) + eps) *
        (s @ folded phi) is the projection of the normed streams without an fp32 normed copy. With 3 modalities the 3
        products side by side, each padded to 32 columns. Made on device once (the cache keeps phi)."""
        norm = self.mhc_norm
        hit = self._folded.get(id(phi))
        if hit is not None and hit[0] is phi.data and hit[1] is norm.weight.data:
            return hit[2]
        nw = phi.data.shape[-1]
        parts = []
        for m in range(norm.num_modality):
            w = ttnn.slice(norm.weight.data, [m, 0, 0, 0], [m + 1, 1, 1, norm.dim])
            part = ttnn.multiply(phi.data, ttnn.reshape(ttnn.transpose(w, -2, -1), [norm.dim, 1]))
            if norm.num_modality > 1:
                part = ttnn.pad(part, [(0, 0), (0, 32 - nw)], 0.0)
            parts.append(part)
        folded = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=-1)
        self._folded[id(phi)] = (phi.data, norm.weight.data, folded)
        return folded

    def _coefs(self, s: ttnn.Tensor, phi: Parameter, where: str, masks) -> tuple[ttnn.Tensor, ...]:
        """(h [R, 24] fp32, h_pre | h_post [R, 24] bf16, Sinkhorn logits [R, 32] fp32, None) of the streams s; with
        fuse_pre_norm on the deferred path (one-modality mHC norm) (h, h_pre | h_post, None, h_res bf16 [R, 16]): the
        Sinkhorn inside the coefficient op."""
        consts = self.coef_consts[where]
        hit, self._stats = self._stats, None
        if hit is not None and hit[0] is s and hit[1] is phi:
            stats = hit[2]
            if isinstance(stats, PendingStats):
                if self.fuse_pre_norm:
                    h, hp, h_res = mhc_fincoef(stats, consts, sk=self.sinkhorn[where])
                    return h, hp, None, h_res
                return *mhc_fincoef(stats, consts), None
            ss, p = stats
        else:
            ss, p = mhc_stats(s, self._phi_folded(phi))
        nm = self.mhc_norm.num_modality
        if nm == 1:
            return *mhc_coef(ss, p, consts), None
        return *mhc_coef(ss, p, consts, masks=list(masks)[:nm], width=phi.data.shape[-1]), None

    def _pre(self, s: ttnn.Tensor, coefs, where: str, nrm: MultiModalityRMSNorm, masks) -> tuple[ttnn.Tensor, ...]:
        """(the sublayer input nrm(sum_n h_pre_n * s_n) bf16, h_res bf16 [R, 16]); with fuse_pre_norm the mix and the
        norm (its exact arithmetic) in one op, with the Sinkhorn beside them unless _coefs made h_res."""
        _, hp, hr, h_res = coefs
        sk = self.sinkhorn[where]
        n = MHC_STREAMS
        nm = nrm.num_modality
        if self.fuse_pre_norm:
            x, h_res2 = mhc_mix_norm(s, hp, n, hr, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n,
                                     MIX_NORM_SK_CORES, nrm._weight_bcast(), list(masks)[:nm] if nm > 1 else None,
                                     inv_dim=1.0 / nrm.dim, norm_eps=nrm.eps)  # fmt: skip
            return x, h_res if h_res is not None else h_res2
        x, h_res = mhc_mix_sk(s, hp, n, hr, None, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n, SINKHORN_CORES)
        return nrm.fused(x, masks if nm > 1 else None, dtype=ttnn.bfloat16), h_res

    def _post(self, s: ttnn.Tensor, hp: ttnn.Tensor, h_res: ttnn.Tensor, out: ttnn.Tensor, where: str,
              masks=None, hc: ttnn.Tensor | None = None) -> ttnn.Tensor:  # fmt: skip
        """s'_i = sum_j h_res_ij s_j + h_post_i * out; returns bf16 [1, 1, R, 12288]. Also leaves the statistics of s'
        for the next sublayer's _coefs (this layer's MLP after attention, the next layer's attention after the MLP);
        with fuse_boundary (on the deferred path, or fuse_mm_boundary) the next sublayer's normed input, h_pre | h_post
        and h_res instead (mhc_boundary + mhc_sinkhorn; `masks`: the rows' modality masks for its pre-norm and mHC norm; `hc`: h_res / h_post as compact tiles if the previous boundary made them)."""
        n, y = MHC_STREAMS, to_bf16(out)
        layer = self if where == "attn" else (self.next_layer[0] if self.next_layer else None)
        if layer is None:
            return mhc_mix(s, h_res, n, y=y, post=hp, n_out=n, post_off=n)
        nxt = "mlp" if where == "attn" else "attn"
        phi = layer.mhc_phi_fused_mlp if where == "attn" else layer.mhc_phi_fused_attn
        defer = layer.mhc_norm.num_modality == 1  # the finish op inside the next coefficient pass
        nrm = (layer.mlp if nxt == "mlp" else layer.attention).pre_norm
        if self.fuse_pre_norm and self.fuse_boundary and (defer or self.fuse_mm_boundary):
            nm = nrm.num_modality
            assert defer or nm == layer.mhc_norm.num_modality, (nm, layer.mhc_norm.num_modality)
            if hc is None:
                hc = mhc_compact(h_res, hp, post_off=n)
            codes = _row_codes(list(masks)[:nm]) if nm > 1 else None
            s_new, hp_n, hr, x, hc_n = mhc_boundary(s, hc, y, layer._phi_folded(phi), layer.coef_consts[nxt],
                                                    nrm._weight_bcast(), codes, inv_dim=1.0 / nrm.dim,
                                                    eps=nrm.eps)  # fmt: skip
            ttnn.deallocate(hc)
            h_res_n = mhc_sinkhorn(hr, layer.sinkhorn[nxt], hc_n)
            ttnn.deallocate(hr)
            layer._fused = (s_new, phi, x, hp_n, h_res_n, hc_n)
            return s_new
        s_new, *stats = mhc_post_stats(s, h_res, y, hp, layer._phi_folded(phi), post_off=n, n=n, defer=defer)
        layer._stats = (s_new, phi, stats[0] if defer else tuple(stats))
        return s_new

    def forward(self, s: ttnn.Tensor, rope: PartialRope, masks: list[ttnn.Tensor], logical_n, *,
                lmasks=None, chunks: RowChunks | None = None) -> ttnn.Tensor:  # fmt: skip
        """s [1, 1, R, 12288] bf16 -> same. `lmasks`: s is row-split over TP ([1, 1, R / tp, 12288]) and lmasks the
        modality masks of those rows; the normed sublayer input is gathered along the rows for the sublayer, whose
        row-parallel output comes back reduce-scattered along the rows. `chunks`: an MoE layer runs on those row
        chunks (MultiHeadMoELayer.forward_chunks)."""
        assert self.sinkhorn, "load_torch_state_dict first"
        lay = self.layout
        lm = masks if lmasks is None else lmasks
        for where, phi, sub in (("attn", self.mhc_phi_fused_attn, self.attention),
                                ("mlp", self.mhc_phi_fused_mlp, self.mlp)):  # fmt: skip
            fused, self._fused = self._fused, None
            hc = None
            if fused is not None and fused[0] is s and fused[1] is phi:
                self._stats = None
                x, coefs, h_res, hc = fused[2], (None, fused[3]), fused[4], fused[5]
            else:
                coefs = self._coefs(s, phi, where, lm)
                x, h_res = self._pre(s, coefs, where, sub.pre_norm, lm)
            if lmasks is not None and chunks is not None and isinstance(sub, MultiHeadMoELayer):
                out = sub.forward_chunks(x, chunks)
                ttnn.deallocate(x)
                s = self._post(s, coefs[1], h_res, out, where, lm, hc)
                continue
            if lmasks is not None:
                # the attention's qkv / gate linears straight from the local rows (all-to-all + all-gather matmul)
                xn = x
                x = lay.rows_full_mm(xn, sub.linear_qkv, (sub.linear_g,)) if sub is self.attention else None
                if x is None:
                    x = lay.rows_full(xn)
                ttnn.deallocate(xn)
                lay.rs_rows = True
            try:
                out = sub(x, rope, masks, logical_n) if sub is self.attention else sub(x, masks)
            finally:
                lay.rs_rows = False
            if lmasks is not None:
                ttnn.deallocate(x)
            s = self._post(s, coefs[1], h_res, out, where, lm, hc)
        return s


class PreAdapter(Module):
    """`PreAdapter`: per-modality fp32 linears with bias (video 48, audio 64, text 5120 -> 12288). The RoPE table
    (the reference's `rope` output) is host work: `layers_magi2.fourier_rope_table`."""

    def __init__(self, layout: MeshLayout, *, width: int = HIDDEN * MHC_STREAMS):
        super().__init__()
        # Input widths padded to whole tiles (zero weight columns), so the input slices stay tile-aligned.
        self.channels = tuple(32 * math.ceil(c / 32) for c in (48, 64, 5120))
        kw = dict(layout=layout, dtype=ttnn.float32, bias=True)
        self.video_embedder = MagiLinear(self.channels[0], width, **kw)
        self.audio_embedder = MagiLinear(self.channels[1], width, **kw)
        self.text_embedder = MagiLinear(self.channels[2], width, **kw)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        state.pop("rope.bands", None)
        for name, c in zip(("video_embedder", "audio_embedder", "text_embedder"), self.channels):
            w = state.get(f"{name}.weight")
            if w is not None and w.shape[1] < c:
                state[f"{name}.weight"] = torch.cat([w, w.new_zeros(w.shape[0], c - w.shape[1])], dim=1)

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor]) -> ttnn.Tensor:
        """x [1, 1, R, 5120] fp32 (each row's channels at the front, zeros after) -> [1, 1, R, 12288] fp32."""
        r = x.shape[2]
        parts = [
            emb(ttnn.slice(x, [0, 0, 0, 0], [1, 1, r, c]) if c < x.shape[-1] else x, dtype=ttnn.float32)
            for emb, c in zip((self.video_embedder, self.audio_embedder, self.text_embedder), self.channels)
        ]
        return select_rows(parts, masks)


class PostAdapter(Module):
    """`PostAdapter`: per-modality fp32 RMSNorm over 12288 and linear to 48 (video) / 64 (audio); text rows 0."""

    def __init__(self, layout: MeshLayout, *, width: int = HIDDEN * MHC_STREAMS):
        super().__init__()
        dev = layout.mesh_device
        self.final_norm_video = MultiModalityRMSNorm(width, mesh_device=dev)
        self.final_norm_audio = MultiModalityRMSNorm(width, mesh_device=dev)
        self.out_dim = 64
        # Both projections write out_dim columns (the video one zero-padded from 48), as the reference's x_out.
        self.final_linear_video = MagiLinear(width, self.out_dim, layout=layout, dtype=ttnn.float32)
        self.final_linear_audio = MagiLinear(width, self.out_dim, layout=layout, dtype=ttnn.float32)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for name in ("final_linear_video.weight", "final_linear_audio.weight"):
            if name in state:
                w = state[name]
                state[name] = torch.cat([w, w.new_zeros(self.out_dim - w.shape[0], w.shape[1])])

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor]) -> ttnn.Tensor:
        """x [1, 1, R, 12288] bf16 -> [1, 1, R, 64] fp32 (video rows: 48 channels then zeros)."""
        v = self.final_linear_video(self.final_norm_video.exact(x), dtype=ttnn.float32)
        a = self.final_linear_audio(self.final_norm_audio.exact(x), dtype=ttnn.float32)
        return select_rows([v, a], masks[:2])


class SplitText:
    """A row-split sequence's (or CFG pair's) text rows for Magi2PreviewTransformer's split embedding: `table` fp32
    [1, 1, U * 32, 12288], the same on every device: every device's row-tiles holding text rows (prompt tokens and
    reference special tokens), the PreAdapter's text embedder output masked to those rows (zeros elsewhere); `maps`
    per embedding row chunk, uint32 row-major [1, 1, 1, >= c / 32] per device: the chunk's row-tile -> its table
    tile (NO_TEXT: none). Only the text rows, not the sequence's rows."""

    NO_TEXT = 0xFFFF

    def __init__(self, table: ttnn.Tensor, maps: list[ttnn.Tensor]):
        self.table, self.maps = table, maps

    def release(self) -> None:
        for t in (self.table, *self.maps):
            ttnn.deallocate(t)
        self.maps = []


class PreviewBlock(Module):
    """A stack of preview layers (`TransformerBlock`), e.g. a few layers for tests or all 40."""

    def __init__(self, layout: MeshLayout, layer_ids: list[int]):
        super().__init__()
        self.layers = ModuleList(PreviewLayer(layout, i) for i in layer_ids)
        layers = list(self.layers)
        for a, b in zip(layers, layers[1:]):
            a.next_layer = (b,)
        self._lmasks = None
        self._chunks = None  # (masks, rows, chunk rows, RowChunks or None)
        self.moe_chunk_rows = 0  # > 0: the MoE layers on row chunks of this many rows per SP device (opt-in)

    def _local_masks(self, masks, lay: MeshLayout) -> ModalityMasks:
        """The modality masks of this TP device's rows, once per masks object."""
        if self._lmasks is None or self._lmasks[0] is not masks:
            self.release_masks()
            self._lmasks = (masks, ModalityMasks(lay.rows_local(m) for m in masks))
        return self._lmasks[1]

    def _row_chunks(self, masks, lay: MeshLayout, rows: int) -> RowChunks | None:
        """The MoE layers' row chunks of `rows` rows per SP device (None: one pass, when they would be one chunk, the
        chunking is off or the masks carry no per-row modality), once per masks object."""
        hit = self._chunks
        if hit is None or hit[0] is not masks or hit[1:3] != (rows, self.moe_chunk_rows):
            if self._chunks is not None and self._chunks[3] is not None:
                self._chunks[3].release()
            c = self.moe_chunk_rows
            ok = c and getattr(masks, "modality", None) is not None and rows > c
            self._chunks = (masks, rows, c, RowChunks(lay, masks, rows, c) if ok else None)
            moe = next((layer.mlp.moe_mlp for layer in self.layers if isinstance(layer.mlp, MultiHeadMoELayer)), None)
            if self._chunks[3] is not None and moe is not None:  # the padding-id masks now, not between activations
                for cm in self._chunks[3].masks:
                    moe._pad_id_mask(cm)
        return self._chunks[3]

    def release_masks(self) -> None:
        """Frees the row-split masks, the row chunks' masks and the shared padding-id masks of the last sequence."""
        if self._lmasks is not None:
            for t in self._lmasks[1]:
                ttnn.deallocate(t)
            if self._lmasks[0].pad_ids is not None:
                ttnn.deallocate(self._lmasks[0].pad_ids)
                self._lmasks[0].pad_ids = None
            self._lmasks = None
        if self._chunks is not None:
            if self._chunks[3] is not None:
                self._chunks[3].release()
            self._chunks = None

    def drop_pending_stats(self, index: int) -> None:
        """Drops the statistics layer `index - 1` left for layer `index` (a cached step skips layer `index`; they
        would hold its input)."""
        if 0 <= index < len(self.layers):
            list(self.layers)[index]._stats = None

    def forward(self, s, rope, masks, logical_n, *, free_input: bool = False, local: bool = False,
                keep_local: bool = False, start: int = 0, end: int | None = None):  # fmt: skip
        """`free_input`: s is the caller's to drop (freed once the row-split copy is made). `local`: s is already
        row-split ([1, 1, R / tp, C], the split embedding's); `keep_local`: return the row-split output. `start` /
        `end`: run only the layers [start, end) (step caching runs the stack in pieces)."""
        layers = list(self.layers)[start:end]
        if not layers:
            return s
        lay = layers[0].layout
        rows = s.padded_shape[-2] * (lay.tp if local else 1)
        if lay.tp > 1 and rows >= BIG_ROWS:  # the row-split residual
            assert rows % (TILE * lay.tp) == 0, s.padded_shape
            lmasks = self._local_masks(masks, lay)
            chunks = self._row_chunks(masks, lay, rows)
            x = s if local else lay.rows_local(s)
            if free_input and not local:
                ttnn.deallocate(s)
            for layer in layers:
                x = layer(x, rope, masks, logical_n, lmasks=lmasks, chunks=chunks)
            return x if keep_local else lay.rows_full(x)
        assert not local, "a row-split input needs the row-split residual"
        for layer in layers:
            s = layer(s, rope, masks, logical_n)
        return s


def get_coords(shape, ref_shape, offset_thw=(0, 0, 0)) -> torch.Tensor:
    """`magi2_preview.get_coords`: rows (t, h, w, T, H, W, ref_T, ref_H, ref_W) over a (T, H, W) grid, fp32."""
    rng = [torch.arange(n, dtype=torch.float32) + o for n, o in zip(shape, offset_thw)]
    grid = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref_shape], dtype=torch.float32).expand(grid.shape[0], -1)
    return torch.cat([grid, meta], dim=-1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """`magi2_preview.sinusoidal_embedding_1d` (positions are t / 1000; scaled back by 1000 inside)."""
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def preview_layout(video_thw: tuple[int, int, int], n_audio: int, n_text: int, ref_hw=()) -> tuple[torch.Tensor, ...]:
    """(coords [n, 9] fp32, modality [n] (0 video, 1 audio, 2 text)) of a preview sequence's tokens in order, as
    `preview_data_proxy.SingleData` packs them: video (T, H, W) raster, audio, text, then per reference image its
    special token (text) and its (1, h, w) latent tokens (video). Image k sits at time T + 2 + k (past the clip, a gap
    of 1), its special token at (h, w) = (-1, -1) of the image's grid."""
    t = video_thw[0]
    audio_ref_t = (n_audio - 1) // 8 + 1  # the proxy's "magic_audio_ref_t"
    coords = [
        get_coords(video_thw, video_thw),  # spatial_rope_interpolation "extra": reference grid = own grid
        get_coords((n_audio, 1, 1), (audio_ref_t, 1, 1)),
        get_coords((n_text, 1, 1), (1, 1, 1), offset_thw=(-n_text, 0, 0)),
    ]
    modality = [0] * math.prod(video_thw) + [1] * n_audio + [2] * n_text
    for k, (h, w) in enumerate(ref_hw):
        t_off = t + 2 + k
        coords.append(torch.tensor([[t_off, -1, -1, 1, h, w, 1, h, w]], dtype=torch.float32))
        coords.append(get_coords((1, h, w), (1, h, w), offset_thw=(t_off, 0, 0)))
        modality += [2] + [0] * (h * w)
    return torch.cat(coords), torch.tensor(modality)


class PreviewSequence:
    """Host-side geometry of one preview sequence, as the data proxy packs it (`preview_data_proxy.SingleData`):
    video tokens (T, H, W) in raster order, then audio, then text, then per reference image its special token (text)
    and its (h, w) latent tokens (video), all real tokens first, padded at the end (the attention's keys stop at the
    token count, a device tensor: `logical_n`). The rows reserve `text_rows` text rows (default `text_slots(n_text)`:
    every prompt of a text bucket gets the same rows) and `ref_rows` reference-image rows (default: the images'
    tokens), so every prompt and image set within those has the same shapes and programs. Holds the device RoPE tables
    and modality masks. `ref_hw`: the latent (h, w) of each reference image (none: text-to-video)."""

    def __init__(self, layout: MeshLayout, video_thw: tuple[int, int, int], n_audio: int, n_text: int,
                 rope_bands: torch.Tensor | None = None, ref_hw=(), text_rows: int | None = None,
                 ref_rows: int | None = None):  # fmt: skip
        self.layout, self.video_thw, self.ref_hw = layout, video_thw, tuple(tuple(x) for x in ref_hw)
        self.n_video, self.n_audio, self.n_text = math.prod(video_thw), n_audio, n_text
        self.ref_lens = [1 + a * b for a, b in self.ref_hw]  # per image: its special token and its latent tokens
        self.n_ref = sum(self.ref_lens)
        self.n = self.n_video + n_audio + n_text + self.n_ref
        text_rows, ref_rows = text_rows or text_slots(n_text), self.n_ref if ref_rows is None else ref_rows
        assert n_text <= text_rows and self.n_ref <= ref_rows, (n_text, text_rows, self.n_ref, ref_rows)
        self.padded = padded_len(self.n_video + n_audio + text_rows + ref_rows, layout.sp)
        self.logical_n = replicated(torch.tensor([[[[self.n]]]], dtype=torch.int32), layout.mesh_device, ttnn.uint32,
                                    ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
        coords, modality = preview_layout(video_thw, n_audio, n_text, self.ref_hw)
        self._modality = modality
        self.coords = coords
        self.rope = PartialRope(self.pad(fourier_rope_table(coords, HEAD_DIM, rope_bands)), HEAD_DIM, layout)
        self.masks = modality_masks(torch.cat([modality, torch.full((self.padded - self.n,), -1)]), layout)
        self.masks.modality = torch.cat([modality, torch.full((self.padded - self.n,), -1)])
        self.masks.pad_rows = torch.arange(self.padded) >= self.n  # the MoE routes these to no expert
        # the row-tiles past the video on some device, to the end of the rows (the text bucket's, not the prompt's)
        local = self.padded // layout.sp
        self.masks.tail = [(max(0, self.n_video - (layout.sp - 1) * local) // TILE, local // TILE)]
        # the rows carrying the diffusion time (noisy video and audio) and those carrying time 0 (text, special tokens,
        # reference image tokens)
        nva = self.n_video + n_audio
        if self.ref_hw:
            rows = torch.arange(self.padded).view(1, 1, -1, 1)
            self.noisy_mask = layout.rows((rows < nva).float())
            self.clean_mask = layout.rows(((rows >= nva) & (rows < self.n)).float())
        else:
            self.noisy_mask = ttnn.add(self.masks[0], self.masks[1])
            self.clean_mask = self.masks[2]
        # row of each reference image's special token
        self.special_rows = [nva + n_text + sum(self.ref_lens[:k]) for k in range(len(self.ref_hw))]

    def release_device_state(self) -> None:
        """Frees the device RoPE tables, masks and time masks (a pair made from this sequence holds its own)."""
        m = self.masks
        tensors = [self.rope.cos, self.rope.sin_s, *m, *(m.bf16 or []), m.onehot, self.noisy_mask, self.clean_mask]
        for t in {id(t): t for t in tensors if t is not None}.values():  # clean_mask is masks[2] without images
            ttnn.deallocate(t)

    def modality_of(self, rows: torch.Tensor) -> torch.Tensor:
        """The modality id of each row (0 video, 1 audio, 2 text; -1 past the tokens)."""
        out = torch.full(rows.shape, -1, dtype=torch.int64)
        real = rows < self.n
        out[real] = self._modality[rows[real]]
        return out

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(x, (0, 0, 0, self.padded - x.shape[0]))

    def rows(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        """Host [rows <= padded, C] in sequence order -> device rows [1, 1, padded, C] sharded over SP."""
        return self.layout.rows(self.pad(x.float()).view(1, 1, self.padded, -1), dtype=dtype)

    def to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        return self.layout.rows_to_torch(x).float().view(self.padded, -1)[: self.n]


class PreviewSequencePair:
    """Two sequences (CFG cond and uncond) in one set of rows: each device holds its rows of the first sequence then
    its rows of the second. Every op but attention is per row; attention runs per sequence (`segments`).
    `release_parts`: the sequences' own device RoPE tables and masks are freed once concatenated (the pair is then
    the only one run; their host geometry stays)."""

    def __init__(self, first: PreviewSequence, second: PreviewSequence, *, release_parts: bool = False):
        self.seqs, self.layout = (first, second), first.layout
        sp = first.layout.sp
        self.local = (first.padded // sp, second.padded // sp)
        r0, r1 = self.local
        self.segments = [(0, r0, first.logical_n), (r0, r0 + r1, second.logical_n)]
        cat = lambda a, b: ttnn.concat([a, b], dim=2)  # noqa: E731  (per device: its rows of each)
        fm, sm = first.masks, second.masks
        self.masks = ModalityMasks(cat(a, b) for a, b in zip(fm, sm))
        if fm.tail and sm.tail:  # each sequence's audio / text row-tiles, the second's after the first's rows
            self.masks.tail = [fm.tail[0], (r0 // TILE + sm.tail[0][0], r0 // TILE + sm.tail[0][1])]
        self.masks.onehot = cat(fm.onehot, sm.onehot)
        self.masks.pad_rows = torch.cat([fm.pad_rows.view(sp, r0), sm.pad_rows.view(sp, r1)], dim=1).reshape(-1)
        self.masks.modality = torch.cat([fm.modality.view(sp, r0), sm.modality.view(sp, r1)], dim=1).reshape(-1)
        self.masks.bf16 = [cat(a, b) for a, b in zip(fm.bf16, sm.bf16)]
        self.noisy_mask = cat(first.noisy_mask, second.noisy_mask)
        self.clean_mask = cat(first.clean_mask, second.clean_mask) if first.ref_hw or second.ref_hw else self.masks[2]
        self.rope = PartialRope.concat_rows(first.rope, second.rope)
        self.n = first.n + second.n
        if release_parts:
            for seq in self.seqs:
                seq.release_device_state()

    def rows(self, xs: list[torch.Tensor]) -> ttnn.Tensor:
        return ttnn.concat([s.rows(x) for s, x in zip(self.seqs, xs)], dim=2)

    def to_host(self, x: ttnn.Tensor) -> list[torch.Tensor]:
        sp, (r0, r1) = self.layout.sp, self.local
        t = self.layout.rows_to_torch(x).float().view(sp, r0 + r1, -1)
        return [t[:, :r0].reshape(sp * r0, -1)[: self.seqs[0].n], t[:, r0:].reshape(sp * r1, -1)[: self.seqs[1].n]]


class Magi2PreviewTransformer(Module):
    """`magi2_preview.Transformer`: PreAdapter (+ per-token time channels), 40 mHC layers, PostAdapter. A forward runs
    one sequence (`forward`) or the CFG pair in one set of rows (`forward_cfg`; the reference packs them as two varlen
    sequences, which never attend to each other). State dict keys are the checkpoint's (`pre_adapter.*`,
    `block.layers.N.*`, `post_adapter.*`); the router uses `expert_bias_ema` as the reference's loader does.
    `trace`: run the 40 layers as a captured trace (after one untraced pass per sequence)."""

    CACHE_MARKER = "magi2_preview_cache_complete"

    def __init__(self, layout: MeshLayout, *, num_layers: int = 40):
        super().__init__()
        self.layout = layout
        self.pre_adapter = PreAdapter(layout)
        self.block = PreviewBlock(layout, list(range(num_layers)))
        self.post_adapter = PostAdapter(layout)
        keep = torch.ones(1, 1, 1, HIDDEN * MHC_STREAMS)
        keep[..., :TIME_CHANNELS] = 0
        self.keep_cols = layout.replicated(keep)
        self.rope_bands = None  # the checkpoint's pre_adapter.rope.bands, for PreviewSequence
        self.trace = False
        self._tracer, self._tracer_sig = None, None
        self._split_cache = None  # (sequence, its split embedding / PostAdapter row-chunk state)
        self.split_embed = True  # False: the embedding and PostAdapter on all rows at once (comparisons)
        self._extras: dict[str, torch.Tensor] = {}

    def sequence(self, video_thw: tuple[int, int, int], n_audio: int, n_text: int, ref_hw=(),
                 text_rows: int | None = None, ref_rows: int | None = None) -> PreviewSequence:  # fmt: skip
        return PreviewSequence(self.layout, video_thw, n_audio, n_text, rope_bands=self.rope_bands, ref_hw=ref_hw,
                               text_rows=text_rows, ref_rows=ref_rows)  # fmt: skip

    def cfg_sequences(self, video_thw: tuple[int, int, int], n_audio: int, n_texts, ref_hw=(), text_rows=(None, None),
                      ref_rows: int | None = None, equal_layouts: bool = False) -> list[PreviewSequence]:  # fmt: skip
        """The CFG pair's sequences (one per text length, with its reserved text rows); both hold the reference images
        (`use_ref_for_uncond`). `equal_layouts`: both reserve the larger of their text rows (the shorter prompt's
        extra rows are padding), so both have the same rows: one set of per-shape buffers (the ring attention's
        gathered K / V) instead of two."""
        rows = [r or text_slots(n) for n, r in zip(n_texts, text_rows)]
        if equal_layouts:
            rows = [max(rows)] * len(rows)
        return [self.sequence(video_thw, n_audio, n, ref_hw, r, ref_rows) for n, r in zip(n_texts, rows)]

    @staticmethod
    def remap_router_bias(state: dict[str, torch.Tensor]) -> None:
        """`magi2_checkpointing._apply_router_bias_ema`: inference routes with the EMA bias."""
        for key in [k for k in state if k.endswith("moe_mlp.router.expert_bias_ema")]:
            state[key[: -len("_ema")]] = state.pop(key)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        self.remap_router_bias(state)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """Loads a safetensors checkpoint directory one submodule at a time (the whole preview is 228 GB)."""
        weight_map = _safetensors_weight_map(checkpoint_dir)
        used = set()
        for prefix, module in self._groups():
            used.update(self.load_group(weight_map, prefix, module))
        unused = sorted(set(weight_map) - used)
        assert not unused, f"checkpoint keys not loaded: {unused[:10]}"
        self._mark_loaded()

    @staticmethod
    def read_group(weight_map: dict[str, str], prefix: str) -> dict[str, torch.Tensor]:
        """The checkpoint tensors under `prefix` (prefix stripped), as stored."""
        from safetensors import safe_open

        keys = [k for k in weight_map if k.startswith(prefix)]
        state = {}
        for path in sorted({weight_map[k] for k in keys}):
            with safe_open(path, framework="pt") as f:
                state.update({k[len(prefix) :]: f.get_tensor(k) for k in keys if weight_map[k] == path})
        return state

    def load_group(self, weight_map: dict[str, str], prefix: str, module: Module) -> list[str]:
        """Loads one submodule (`pre_adapter.`, `post_adapter.`, `block.layers.N.`) from the checkpoint; returns the
        keys used. load_checkpoint's per-group step (the real-weight tests call it on single layers)."""
        state = self.read_group(weight_map, prefix)
        keys = [prefix + k for k in state]
        self.remap_router_bias(state)
        if "rope.bands" in state:
            self.rope_bands = state["rope.bands"].float().clone()
        self._extras.update({prefix + k: v.clone() for k, v in state.items() if self._is_extra(k)})
        module.load_torch_state_dict(state)
        return keys

    def _groups(self) -> list[tuple[str, Module]]:
        groups = [("pre_adapter.", self.pre_adapter), ("post_adapter.", self.post_adapter)]
        return groups + [(f"block.layers.{i}.", layer) for i, layer in enumerate(self.block.layers)]

    @staticmethod
    def _is_extra(key: str) -> bool:
        """Checkpoint entries kept as module state other than Parameters (not in a tensorbin cache)."""
        return key in ("attention.sinks", "rope.bands") or key.startswith(("mhc_alpha_", "mhc_bias_"))

    def save_cache(self, cache_dir: str) -> None:
        """Device tensors as tensorbin files plus the small non-Parameter state (`extras.pt`), after load_checkpoint."""
        self.save(cache_dir)
        torch.save(self._extras, os.path.join(cache_dir, "extras.pt"))
        open(os.path.join(cache_dir, self.CACHE_MARKER), "w").close()

    @classmethod
    def cache_exists(cls, cache_dir: str) -> bool:
        return os.path.exists(os.path.join(cache_dir, cls.CACHE_MARKER))

    def load_cache(self, cache_dir: str) -> None:
        self.load(cache_dir)
        extras = torch.load(os.path.join(cache_dir, "extras.pt"))
        for prefix, module in self._groups():
            state = {k[len(prefix) :]: v for k, v in extras.items() if k.startswith(prefix)}
            if "rope.bands" in state:
                self.rope_bands = state["rope.bands"].float().clone()
            if state:
                module.load_torch_state_dict(state, strict=False)
        self._mark_loaded()
        for m in self._all_modules():  # the score bounds now, not by a host read inside a forward
            if isinstance(m, PreviewAttention):
                m.prepare_score_bound()

    def prepare_expert_weights(self) -> int:
        """Every MoE layer's expert weights and routing tables, made now (and one device sync) instead of in the first
        denoising step. Returns the number of MoE layers."""
        moes = [m for m in self._all_modules() if isinstance(m, CoreMultiHeadMoE)]
        for m in moes:
            m.prepare()
        if moes:
            ttnn.synchronize_device(self.layout.mesh_device)
        return len(moes)

    def keep_forward_weights(self) -> None:
        """The pipeline's resident weights, after loading (and the low-precision configuration): the layouts the
        forward derives from the loaded weights made now instead of in the first step, and the loaded weights it then
        no longer reads freed. Multi-modality linears keep their K-concatenated and video-block weights, the MoE
        layers their stacked merge / fc2 weight. The model can no longer be saved, retyped or evicted."""
        for layer in self.block.layers:
            att, mlp = layer.attention, layer.mlp
            if att.num_modality > 1:
                for lin in (att.linear_qkv, att.linear_g, att.linear_proj):
                    lin.keep_forward_layouts()
            if isinstance(mlp, MultiHeadMoELayer):
                mlp.keep_forward_weights()
            elif mlp.num_modality > 1:
                for lin in (mlp.up_gate_proj, mlp.down_proj):
                    lin.keep_forward_layouts()
            # made now, beside the weights, not by the first forward between its activations (there they split the
            # free DRAM the refiner needs after the preview): the folded mHC projections and, for the row-split
            # residual's single-modality attention, the gate's and output projection's gathered TP shards
            # (MeshLayout.rows_full_mm, matmul_sum)
            layer._phi_folded(layer.mhc_phi_fused_attn)
            layer._phi_folded(layer.mhc_phi_fused_mlp)
            if self.layout.tp > 1 and att.num_modality == 1:
                self.layout.gathered_weight(att.linear_g.weight.data, 3)
                self.layout.gathered_weight(att.linear_proj.weight.data, 2)
        ttnn.synchronize_device(self.layout.mesh_device)

    def set_low_precision(self) -> None:
        """The lossy low-precision configuration: bf16 linears' weights in bfloat8_b (HiFi2, fp32 accumulation; the
        MoE split linear on HiFi2 too); the routed experts' own configuration (CoreMultiHeadMoE.set_low_precision);
        the pre-norms as the fused op below BIG_ROWS rows; ring attention at LoFi with bf8 K / V, one Q chunk per
        core where possible and the row sums on the math thread. Router, mHC, q / k norms, RoPE and adapters stay as
        they are."""
        dev = self.layout.mesh_device
        self.release_trace()
        linear = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=True)  # fmt: skip
        sdpa = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False,
            packer_l1_acc=False)  # fmt: skip
        for mod in self._all_modules():
            if isinstance(mod, MagiLinear) and mod.weight.dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
                mod.compute = linear
                if mod.weight.dtype == ttnn.bfloat16:
                    w = ttnn.typecast(mod.weight.data, ttnn.bfloat8_b)
                    mod.weight.dtype = ttnn.bfloat8_b
                    mod.weight.data = w
            elif isinstance(mod, CoreMultiHeadMoE):
                mod.set_low_precision()
            elif isinstance(mod, MultiModalityRMSNorm):
                mod.lp_fused = True
            elif isinstance(mod, PreviewAttention):
                mod.sdpa_compute, mod.kv_bf8, mod.single_k_chunk = sdpa, True, SDPA_K_CHUNK
                mod.matmul_row_sums = True
                mod._sdpa_configs = {}
        logger.info("preview DiT: low-precision configuration")

    def prepare_text(self, seq: PreviewSequence, text_feat: torch.Tensor,
                     ref_special: torch.Tensor | None = None) -> ttnn.Tensor:  # fmt: skip
        """Text rows of the PreAdapter output (fp32 [1, 1, padded, 12288], zero on other rows), once per prompt.
        `ref_special` [images, 5120]: the reference images' special-token embeddings (text rows too). Only each
        device's tail rows (`masks.tail`: from the first row past the video on some device to the end, which holds
        every text row) go to the device and through the embedder, masked to the text rows and patched into a zero
        tensor made on device: not the whole sequence's [rows, 5120] input."""
        local = seq.padded // self.layout.sp
        out = ttnn.moreh_full([1, 1, local, HIDDEN * MHC_STREAMS], 0.0, self.layout.mesh_device, dtype=ttnn.float32)
        self._patch_text_rows(out, 0, seq, text_feat, ref_special)
        return out

    def prepare_pair_text(self, pair: PreviewSequencePair, text_feats, ref_special=None) -> ttnn.Tensor:
        """prepare_text of both CFG sequences straight into one pair tensor (each device: its rows of the first
        sequence, then of the second; as pair_text_rows of the two), without the two sequences' own tensors."""
        r0, r1 = pair.local
        out = ttnn.moreh_full([1, 1, r0 + r1, HIDDEN * MHC_STREAMS], 0.0, self.layout.mesh_device,
                              dtype=ttnn.float32)  # fmt: skip
        for offset, seq, feat in zip((0, r0), pair.seqs, text_feats):
            self._patch_text_rows(out, offset, seq, feat, ref_special)
        return out

    def _patch_text_rows(self, out: ttnn.Tensor, offset: int, seq: PreviewSequence, text_feat: torch.Tensor,
                         ref_special: torch.Tensor | None) -> None:  # fmt: skip
        """Writes seq's text rows of the PreAdapter output into out's rows offset ... (each device's rows)."""
        lay, nva = self.layout, seq.n_video + seq.n_audio
        sp, local = lay.sp, seq.padded // lay.sp
        first, end = seq.masks.tail[0]
        assert end * TILE == local, (seq.masks.tail, local)
        feat = torch.zeros(seq.n, text_feat.shape[-1])  # per token: its text feature (text and special rows)
        feat[nva : nva + seq.n_text] = text_feat.float()
        if seq.special_rows:
            assert ref_special is not None and ref_special.shape[0] == len(seq.special_rows), "one token per image"
            feat[seq.special_rows] = ref_special.float()
        rows = (torch.arange(sp) * local)[:, None] + torch.arange(first * TILE, local)[None, :]  # [sp, tail rows]
        is_text = (rows >= nva) & (rows < seq.n) & (seq.modality_of(rows) == 2)
        x = torch.zeros(*rows.shape, self.pre_adapter.channels[2])
        x[is_text, : feat.shape[-1]] = feat[rows[is_text]]
        xt = lay.rows(x.view(1, 1, -1, x.shape[-1]))
        mt = lay.rows(is_text.float().view(1, 1, -1, 1))
        yt = self.pre_adapter.text_embedder(xt, dtype=ttnn.float32)
        ttnn.deallocate(xt)
        y = ttnn.multiply(yt, mt)
        for t in (yt, mt):
            ttnn.deallocate(t)
        patch_row_blocks(out, y, [offset // TILE + first], end - first)
        ttnn.deallocate(y)

    @staticmethod
    def pair_text_rows(rows: list[ttnn.Tensor]) -> ttnn.Tensor:
        return ttnn.concat(rows, dim=2)

    def row_split(self, seq) -> bool:
        """Whether seq (a PreviewSequence or pair) runs on the row-split residual: then the embedding and the
        PostAdapter run on each device's rows in fixed row chunks (`prepare_split_text`, `_embed_split`)."""
        seqs = seq.seqs if isinstance(seq, PreviewSequencePair) else (seq,)
        big = self.layout.tp > 1 and sum(q.padded for q in seqs) // self.layout.sp >= BIG_ROWS
        return big and self.split_embed

    def prepare_run_text(self, seq, text_feats, ref_special=None):
        """The text rows a forward / forward_cfg of seq takes: `prepare_split_text` on the row-split residual, else
        prepare_text / prepare_pair_text."""
        if self.row_split(seq):
            return self.prepare_split_text(seq, text_feats, ref_special)
        if isinstance(seq, PreviewSequencePair):
            return self.prepare_pair_text(seq, text_feats, ref_special)
        return self.prepare_text(seq, text_feats[0] if isinstance(text_feats, (list, tuple)) else text_feats,
                                 ref_special)  # fmt: skip

    def _split_plan(self, seq) -> tuple[int, list[int]]:
        """(c, starts): the split embedding's / PostAdapter's row chunks of each device's R / tp rows."""
        rl = sum(q.padded for q in self._seqs(seq)) // (self.layout.sp * self.layout.tp)
        return row_chunk_starts(rl, EMBED_CHUNK_ROWS // self.layout.tp)

    @staticmethod
    def _seqs(seq) -> tuple:
        return seq.seqs if isinstance(seq, PreviewSequencePair) else (seq,)

    def prepare_split_text(self, seq, text_feats, ref_special=None) -> SplitText:
        """The text rows of a row-split sequence or CFG pair (`SplitText`; text_feats one per sequence): the rows of
        the prompt tokens and reference special tokens, tile-aligned as each device holds them, through the text
        embedder once and masked to the text rows. Text values as prepare_text's (the same products; the embedder's
        matmul over other rows)."""
        lay = self.layout
        sp, tp = lay.sp, lay.tp
        seqs = self._seqs(seq)
        feats = [text_feats] if not isinstance(text_feats, (list, tuple)) else list(text_feats)
        assert len(feats) == len(seqs)
        table, idx, base = [], [], 0
        for q, f in zip(seqs, feats):  # per padded row (device order of the sequence) its row of the token table
            nva = q.n_video + q.n_audio
            row = torch.full((q.padded,), -1, dtype=torch.int64)
            row[nva : nva + q.n_text] = base + torch.arange(q.n_text)
            table.append(f.float())
            base += q.n_text
            if q.special_rows:
                assert ref_special is not None and ref_special.shape[0] == len(q.special_rows), "one token per image"
                row[torch.tensor(q.special_rows)] = base + torch.arange(len(q.special_rows))
                table.append(ref_special.float())
                base += len(q.special_rows)
            idx.append(row.view(sp, -1))
        tokens = torch.cat(table)
        idx = torch.cat(idx, dim=1)  # [sp, R]
        rows = idx.shape[1]
        rl, rt = rows // tp, rows // (tp * TILE)
        dev = idx.view(sp, tp, rt, TILE)
        has = (dev >= 0).any(-1)  # [sp, tp, rt]
        where = has.nonzero()  # (s, t, r) of every text row-tile, a table tile each
        tile_of = torch.full((sp, tp, rt), SplitText.NO_TEXT, dtype=torch.int64)
        tile_of[has] = torch.arange(where.shape[0])
        sel = dev[has].reshape(-1)  # the table's rows: token row or -1
        u = max(1, where.shape[0])
        x = torch.zeros(u * TILE, self.pre_adapter.channels[2])
        m = torch.zeros(u * TILE, 1)
        real = sel >= 0
        x[: sel.numel()][real, : tokens.shape[-1]] = tokens[sel[real]]
        m[: sel.numel()][real] = 1.0
        xt, mt = lay.replicated(x), lay.replicated(m)
        yt = self._embedder(self.pre_adapter.text_embedder, xt)
        ttnn.deallocate(xt)
        out = ttnn.multiply(yt, mt)
        for t_ in (yt, mt):
            ttnn.deallocate(t_)
        c, starts = self._split_plan(seq)
        width = 16 * -(-(c // TILE) // 16)
        dims = [None, None, None, None]
        dims[0], dims[2] = lay.tp_axis, lay.sp_axis
        maps = []
        for start in starts:
            mp = torch.full((tp, 1, sp, width), SplitText.NO_TEXT, dtype=torch.int32)
            mp[..., : c // TILE] = tile_of[:, :, start // TILE : (start + c) // TILE].permute(1, 0, 2).unsqueeze(1)
            maps.append(tensor.from_torch(mp, device=lay.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                          mesh_axes=dims))  # fmt: skip
        return SplitText(out, maps)

    @staticmethod
    def _embedder(lin: MagiLinear, x: ttnn.Tensor) -> ttnn.Tensor:
        """An adapter linear (fp32, with bias) for the split embedding: x @ W, then + bias as an fp32 add (exact),
        not ttnn.linear's fused bias, whose program (picked by the row count) rounds the bias sum: at least as close
        to float64 as the whole-row embedding (test_split_embed_post)."""
        y = matmul(x, lin.weight.data, compute=lin.compute, dtype=ttnn.float32)
        out = ttnn.add(y, lin.bias.data)
        ttnn.deallocate(y)
        return out

    def _split_state(self, seq) -> dict:
        """Per row chunk of each device's rows: the masks the split embedding / PostAdapter read (m0, m1, the clean
        and noisy masks), once per sequence."""
        hit = self._split_cache
        if hit is not None and hit[0] is seq:
            return hit[1]
        self.release_split_state()
        lay = self.layout
        c, starts = self._split_plan(seq)
        full = [lay.rows_local(t) for t in (seq.masks[0], seq.masks[1], seq.clean_mask, seq.noisy_mask)]
        chunks = [[ttnn.slice(t, [0, 0, a, 0], [1, 1, a + c, t.shape[-1]]) for t in full] for a in starts]
        for t in full:
            ttnn.deallocate(t)
        state = {"c": c, "starts": starts, "masks": chunks, "rows": sum(q.padded for q in self._seqs(seq)) // lay.sp}
        self._split_cache = (seq, state)
        return state

    def release_split_state(self) -> None:
        if self._split_cache is not None:
            for ms in self._split_cache[1]["masks"]:
                for t in ms:
                    ttnn.deallocate(t)
            self._split_cache = None

    def _embed_split(self, seq, x: ttnn.Tensor, text: SplitText, t: float) -> ttnn.Tensor:
        """`embed` born row-split: each device's rows of x ([1, 1, R / tp, 64]) through the video / audio embedders
        and embed_rows (text from `text`) in fixed row chunks -> the first layer's row-split input [1, 1, R / tp,
        12288] bf16. The same per-row ops as embed (each row's own products, the elementwise tail bit-identical)."""
        st, pa = self._split_state(seq), self.pre_adapter
        e_t, e_0 = self._time_rows(t)
        xl = self.layout.rows_local(x)
        c, outs = st["c"], []
        for j, (start, (m0, m1, clean, noisy)) in enumerate(zip(st["starts"], st["masks"])):
            xc = ttnn.slice(xl, [0, 0, start, 0], [1, 1, start + c, xl.shape[-1]])
            v, a = self._embedder(pa.video_embedder, xc), self._embedder(pa.audio_embedder, xc)
            ttnn.deallocate(xc)
            outs.append(embed_rows(v, a, text.table, m0, m1, clean, noisy, self.keep_cols, e_t, e_0,
                                   text_map=text.maps[j]))  # fmt: skip
            for t_ in (v, a):
                ttnn.deallocate(t_)
        ttnn.deallocate(xl)
        for t_ in (e_t, e_0):
            ttnn.deallocate(t_)
        return concat_chunks(outs, st["starts"], c)

    def _post_split(self, seq, xl: ttnn.Tensor) -> ttnn.Tensor:
        """The PostAdapter on the row-split output ([1, 1, R / tp, 12288] bf16) in fixed row chunks, with the whole
        input's matmul blocking; the narrow output gathered over TP: [1, 1, R, 64] fp32 (as post_adapter's)."""
        st, post, lay = self._split_state(seq), self.post_adapter, self.layout
        c, outs = st["c"], []
        lay.cfg_rows = st["rows"]
        try:
            for start, (m0, m1, _, _) in zip(st["starts"], st["masks"]):
                xc = ttnn.slice(xl, [0, 0, start, 0], [1, 1, start + c, xl.shape[-1]])
                nv = post.final_norm_video.exact(xc)
                v = post.final_linear_video(nv, dtype=ttnn.float32)
                ttnn.deallocate(nv)
                na = post.final_norm_audio.exact(xc)
                a = post.final_linear_audio(na, dtype=ttnn.float32)
                ttnn.deallocate(na)
                ttnn.deallocate(xc)
                outs.append(select_rows([v, a], [m0, m1]))
                for t_ in (v, a):
                    ttnn.deallocate(t_)
        finally:
            lay.cfg_rows = None
        out = concat_chunks(outs, st["starts"], c)
        full = lay.rows_full(out)
        ttnn.deallocate(out)
        return full

    def forward(self, seq: PreviewSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor,
                audio_tokens: torch.Tensor, t: float, ref_tokens=(), step_cache=None
                ) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """video_tokens [T*H*W, 48], audio_tokens [A, 64] (host, fp32), t the scheduler timestep (0..1000), ref_tokens
        each reference image's latent tokens [h*w, 48] (raster order) -> velocity (video [T*H*W, 48], audio [A, 64])
        fp32 on host. `step_cache`: runs the layers instead of the plain stack (step caching,
        `pipelines.magi2.step_cache_magi2.PreviewStepCache`)."""
        x = seq.rows(self._noisy_rows(seq, video_tokens, audio_tokens, ref_tokens))
        return self._split(seq, self._run(seq, x, text_rows, t, seq.logical_n, step_cache))

    def forward_cfg(self, pair: PreviewSequencePair, text_rows: ttnn.Tensor, video_tokens: torch.Tensor,
                    audio_tokens: torch.Tensor, t: float, ref_tokens=(), step_cache=None
                    ) -> list[tuple[torch.Tensor, torch.Tensor]]:  # fmt: skip
        """Both CFG sequences of `pair` in one pass (same noisy tokens and reference images, text_rows = both
        sequences' prepare_text rows concatenated per device: `pair_text_rows`) -> [(video, audio) of the first,
        (video, audio) of the second]. `step_cache` as in `forward`."""
        x = pair.rows([self._noisy_rows(s, video_tokens, audio_tokens, ref_tokens) for s in pair.seqs])
        outs = self._run(pair, x, text_rows, t, pair.segments, step_cache)
        return [self._split(s, o) for s, o in zip(pair.seqs, outs)]

    def _noisy_rows(self, seq: PreviewSequence, video_tokens: torch.Tensor, audio_tokens: torch.Tensor,
                    ref_tokens=()) -> torch.Tensor:  # fmt: skip
        """The video / audio embedders' input rows: the noisy tokens, then (with reference images) zero text rows
        and each image's latent tokens after its special token's row."""
        nv, na = seq.n_video, seq.n_audio
        assert len(ref_tokens) == len(seq.ref_hw), "the sequence's reference images"
        x = torch.zeros(seq.n if seq.ref_hw else nv + na, self.pre_adapter.channels[0])
        x[:nv, : video_tokens.shape[-1]] = video_tokens
        x[nv : nv + na, : audio_tokens.shape[-1]] = audio_tokens
        for row, (h, w), tokens in zip(seq.special_rows, seq.ref_hw, ref_tokens):
            assert tokens.shape[0] == h * w, (tokens.shape, h, w)
            x[row + 1 : row + 1 + h * w, : tokens.shape[-1]] = tokens
        return x

    @staticmethod
    def _split(seq: PreviewSequence, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nv, na = seq.n_video, seq.n_audio
        return out[:nv, :48], out[nv : nv + na, :64]

    def _time_rows(self, t: float) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """(e_t, e_0): the time channels of t / 1000 and of 0, fp32 [1, 1, 1, 12288] replicated."""
        emb = sinusoidal_embedding_1d(TIME_CHANNELS, torch.tensor([t / 1000.0, 0.0]))
        emb = torch.nn.functional.pad(emb, (0, HIDDEN * MHC_STREAMS - TIME_CHANNELS)).view(2, 1, 1, 1, -1)
        return self.layout.replicated(emb[0]), self.layout.replicated(emb[1])

    def embed(self, seq, x: ttnn.Tensor, text_rows: ttnn.Tensor, t: float) -> ttnn.Tensor:
        """PreAdapter on the noisy rows x plus the prepared text rows, the time channels written over the first 64
        (`Transformer.forward`: sinusoidal of t / 1000 on the noisy video / audio rows, of 0 on text and reference
        image rows): the first layer's input, bf16 [1, 1, R, 12288]."""
        pa = self.pre_adapter
        v = pa.video_embedder(x, dtype=ttnn.float32)
        a = pa.audio_embedder(x, dtype=ttnn.float32)
        e_t, e_0 = self._time_rows(t)
        m = seq.masks
        # bf16((v * m0 + a * m1 + text) * keep + (noisy * e_t + clean * e_0)) as one op (clean = m2 without images)
        return embed_rows(v, a, text_rows, m[0], m[1], seq.clean_mask, seq.noisy_mask, self.keep_cols, e_t, e_0)

    def _run(self, seq, x: ttnn.Tensor, text_rows: ttnn.Tensor, t: float, logical_n, step_cache=None):
        """PreAdapter + time channels, the 40 layers and the PostAdapter on device rows x; `seq` a PreviewSequence
        or PreviewSequencePair (its masks, RoPE and to_host). `step_cache`: runs the layers (untraced; it frees h)."""
        if isinstance(text_rows, SplitText):  # the row-split residual from the embedding to the PostAdapter
            h = self._embed_split(seq, x, text_rows, t)
            ttnn.deallocate(x)
            if step_cache is not None:
                s = step_cache.run(self, h, seq, logical_n, local=True)
            else:
                s = self._block_traced(h, seq, logical_n, local=True) if self.trace else None
            if s is None:
                s = self.block(h, seq.rope, seq.masks, logical_n, local=True, keep_local=True)
            del h
            out = self._post_split(seq, s)
            if not self.trace or step_cache is not None:
                ttnn.deallocate(s)
            return seq.to_host(out)
        h = self.embed(seq, x, text_rows, t)
        ttnn.deallocate(x)
        if step_cache is not None:
            s = step_cache.run(self, h, seq, logical_n, local=False)
            del h
            return seq.to_host(self.post_adapter(s, seq.masks))
        s = self._block_traced(h, seq, logical_n) if self.trace else None
        if s is None:  # untraced: h is freed inside, once its row-split copy is made (a trace keeps its input)
            s = self.block(h, seq.rope, seq.masks, logical_n, free_input=True)
        del h
        return seq.to_host(self.post_adapter(s, seq.masks))

    def _block_traced(self, h: ttnn.Tensor, seq, logical_n, local: bool = False) -> ttnn.Tensor | None:
        """The 40 layers as a captured trace (no host dispatch per op). One trace at a time, keyed by the sequence:
        a new sequence releases it and runs untraced once (which makes the per-shape constants and programs), the
        next call captures. Nothing persistent is allocated while a trace is live, except by its own capture."""
        from ....utils.tracing import Tracer

        sig = self._tracer_sig  # holds the sequence itself: an id could be recycled by a new sequence
        if sig is None or sig[0] is not seq or sig[1] != h.shape[2]:
            self.release_trace()
            self._tracer_sig = (seq, h.shape[2])
            return None
        if self._tracer is None:
            self._tracer = Tracer(lambda x: self.block(x, seq.rope, seq.masks, logical_n, local=local,
                                                       keep_local=local), device=self.layout.mesh_device)  # fmt: skip
        return self._tracer(h, tracer_blocking_execution=False)

    def release_run_buffers(self) -> None:
        """Frees what a forward leaves for the next one that is not a weight: the MoE layers' last routing (tests),
        the row-split masks, the MoE row chunks' masks and the padding id masks of the last sequence."""
        for m in self._all_modules():
            if getattr(m, "last_routing", None) is not None:
                ttnn.deallocate(m.last_routing)
                m.last_routing = None
        self.block.release_masks()
        self.release_split_state()

    def release_trace(self) -> None:
        if self._tracer is not None:
            self._tracer.release_trace()
        self._tracer, self._tracer_sig = None, None


def _safetensors_weight_map(checkpoint_dir: str) -> dict[str, str]:
    """Tensor name -> file for a HF-style safetensors directory (index or single file)."""
    import json

    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return {k: os.path.join(checkpoint_dir, v) for k, v in json.load(f)["weight_map"].items()}
    from safetensors import safe_open

    single = os.path.join(checkpoint_dir, "model.safetensors")
    with safe_open(single, framework="pt") as f:
        return {k: single for k in f.keys()}
