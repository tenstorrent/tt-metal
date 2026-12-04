# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One DeepSeek-V4.1-Flash block for the prefill (eager), ``model.py`` ``Block.forward``:

    attn_pre, attn_post, attn_comb = hc_mixes(x, hc_attn_*)        # this block's attention site
    x = hc_post(attn(attn_norm(hc_pre(x, pre_mix))), x, attn_post, attn_comb)
    ffn_pre, ffn_post, ffn_comb = hc_mixes(x, hc_ffn_*)
    x = hc_post(ffn(ffn_norm(hc_pre(x, attn_pre))), x, ffn_post, ffn_comb)
    return x, ffn_pre                                              # ffn_pre collapses the NEXT block's attention input

SINGLE-PASS mHC: each site's collapse uses the PREVIOUS site's ``pre`` (layer 0's is the identity one-hot [1, 0, 0, 0]),
where V4-Flash collapsed each site with its own. The mixes themselves are V4-Flash's (``tt/v4/mhc_math.py``), so
``V41HyperConnection`` is ``TtHyperConnection`` with the mix row and the collapse split apart; the ``pre`` handed between
sites is the fp32 ``[1, 1, S_l, 32]`` mix row (columns 0..3 meaningful).

Streams: a LIST of 4 bf16 ``[1, 1, S_l, D_l]`` (SP on S, TP on D), as V4-Flash.
"""

from __future__ import annotations

import os

from loguru import logger  # jw
from typing import Optional

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.v4 import mhc_math as M
from models.demos.deepseek_v3_d_p.tt.v4.hyper_connection import TtHyperConnection
from models.demos.deepseek_v3_d_p.tt.v4.trace_island import TraceIsland, copy_into

from .attention import V41CSA, V41SWA, V41CSAConsumer, V41CSAReindex

# DS41F-0068: a ragged final chunk on the attention islands (default on with A3); 0 = eager attention for it
A3_RAGGED = os.environ.get("PREFILL_V41_A3_RAGGED", "1") == "1"
# WS2 (prefill TTFT plan 1.5, byte-identical): each mHC site stacks its four streams to fp32 once (mixes) and reuses that
# stack for its collapse (V41_MHC_REUSE_STACK) and, with V41_MHC_REUSE_X5, for its hc_post's 5-slab stack -- the same values
# as the per-call stacks, so the same sums. Six concat + typecast pairs per layer become two.
REUSE_STACK = os.environ.get("V41_MHC_REUSE_STACK", "0") == "1"
REUSE_X5 = REUSE_STACK and os.environ.get("V41_MHC_REUSE_X5", "0") == "1"
from . import hostprof as HP
from .moe import build_v41_moe

HC = M.HC
_JW_BF16_STACK = (
    os.environ.get("V41_MHC_BF16_STACK", "0") == "1"
    and os.environ.get("V41_MHC_FUSED_MIX", "0") == "1"
    and os.environ.get("V41_MHC_FUSED_COLLAPSE", "0") == "1"
)


class V41HyperConnection(TtHyperConnection):
    """``mixes(streams) -> (pre_row, post_row, comb_row)`` and ``collapse(streams, pre_row) -> bf16 [1, 1, S_l, D_l]``;
    ``mix`` (the hc_post) is inherited.

    DS41F-0037 C-P1 (the prefill is host-issue bound): STACKED is the default (``V41_MHC_STACKED=0`` = per-stream ops;
    a warm 1536-token chunk 2.7 -> 1.9 s, worst export PCC 0.978315 -> 0.978125). ``V41_MHC_HOST_SINKHORN=1``: the
    device computes the TP-reduced logit row, the host the rest of ``mixes`` (affine, sigmoid, softmax, 20 Sinkhorn
    iterations: ~90 tiny programs on the device) on the 8 SP shards, and uploads pre / post / comb."""

    def __init__(self, device, *, fn, base, scale, hidden, hc_eps=1e-6, **kw):
        super().__init__(device, fn=fn, base=base, scale=scale, hidden=hidden, hc_eps=hc_eps, **kw)
        self.stacked = os.environ.get("V41_MHC_STACKED", "1") == "1"
        self.host_sinkhorn = os.environ.get("V41_MHC_HOST_SINKHORN", "0") == "1"
        # WS2 (prefill TTFT plan 1.5, byte-identical, the same ops on the same values):
        #   V41_MHC_MM_CFG=1  the mix row's big fp32 matmuls (Xf @ FN_STACK [1, 4, S_l, D_l] x [1, 4, D_l, 32]) on an explicit
        #                     reuse program with in0_block_w 2 -- the default's K grouping: bit-identical, 100.9 -> 43.6 us on
        #                     one chip at S_l 512 / D_l 1280 (ws2/mhc_micro.py T1); other shapes keep the default program
        #   V41_MHC_L1=1      the big fp32 products of the weighted sums (collapse, hc_post) and the sum of squares in L1
        #                     instead of DRAM: 119.5 -> 63.5 us per weighted sum, bit-identical (T2); =2 also the stacks
        self.mm_cfg = os.environ.get("V41_MHC_MM_CFG", "0") == "1"
        self.l1 = int(os.environ.get("V41_MHC_L1", "0") or 0)
        self._big_pcs: dict = {}
        self.fused_tail = None
        if (
            os.environ.get("V41_MHC_FUSED_TAIL", "0") == "1"
        ):  # WS2 lever D (mhc_fused_tail.py): the mixes tail as one program
            from .mhc_fused_tail import FusedTail

            Wt, Kt = M.prep_hyper_connection(fn, base, scale, int(hidden)), M.sinkhorn_constants(float(hc_eps))
            hcon = {k: Wt[k] for k in ("SV", "BV", "COMB_MASK", "ONE_COL", "R_SOFT")}
            hcon.update({k: Kt[k] for k in ("R_AUG", "C_AUG", "EPS_COMB")})
            self.fused_tail = FusedTail(device, self, hcon, self.sinkhorn_iters)
        self.ONES_STACK = None
        if (
            self.mm_cfg and self.stacked
        ):  # ONES per stream ([1, H, D_l, 32], the same column per stream): the sum of squares
            # on the explicit program too -- bit-identical to the broadcast default, 101.2 -> 43.7 us (ws2/mhc_micro2.py T1b)
            Wp = M.prep_hyper_connection(fn, base, scale, int(hidden))
            self.ONES_STACK = self._const(Wp["ONES"].view(1, HC, Wp["ONES"].shape[1], M.ROW), tp_dim=2)
        if self.host_sinkhorn:
            W = M.prep_hyper_connection(fn, base, scale, int(hidden))
            K = M.sinkhorn_constants(float(hc_eps))
            self._h = {k: W[k].float() for k in ("SV", "BV", "COMB_MASK", "ONE_COL", "R_SOFT")}
            self._h.update({k: K[k].float() for k in ("R_AUG", "C_AUG", "EPS_COMB")})

    def _host_rows(self, t) -> torch.Tensor:
        """[S, 32] fp32: the SP shards of a TP-replicated [1, 1, S_l, 32] row tensor, in SP order (TP replica 0)."""
        rows, cols = (int(v) for v in self.device.shape)
        devs = ttnn.get_device_tensors(t)
        if self.sp_axis == 0:
            pick = [devs[r * cols] for r in range(rows)]
        else:
            pick = [devs[c] for c in range(cols)]
        return torch.cat([ttnn.to_torch(d).float().reshape(-1, M.ROW) for d in pick], dim=0)

    def _upload_rows(self, x: torch.Tensor):
        """[S, 32] fp32 host -> [1, 1, S_l, 32] fp32 TILE, SP-sharded on the rows, replicated over TP."""
        return ttnn.from_torch(
            x.reshape(1, 1, -1, M.ROW).contiguous(),
            device=self.device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=self.memory_config,
            mesh_mapper=self._mesh_mapper(sp_dim=2),
        )

    def _mixes_host(self, mix):
        """The device formulas of ``mixes`` below on the host, in fp32 (same constants, same order)."""
        h = self._h
        aff = self._host_rows(mix) * h["SV"] + h["BV"]
        ttnn.deallocate(mix)
        sig = torch.sigmoid(aff)
        pre = sig + self.hc_eps
        post = sig * 2.0
        E = torch.exp(aff.clamp(-M.EXP_CLAMP, M.EXP_CLAMP)) * h["COMB_MASK"] + h["ONE_COL"]
        X = E / (E @ h["R_SOFT"])
        X = X + h["EPS_COMB"]
        X = X / (X @ h["C_AUG"])
        for _ in range(self.sinkhorn_iters - 1):
            X = X / (X @ h["R_AUG"])
            X = X / (X @ h["C_AUG"])
        return self._upload_rows(pre), self._upload_rows(post), self._upload_rows(X)

    # ---- WS2 byte-identical program / placement levers (V41_MHC_MM_CFG, V41_MHC_L1) -------------------------------------
    def _big_pc(self, a, b):
        """The validated explicit program for ``a [1, B, S_l, D_l] @ b [1, B, D_l, 32]`` (same batch), else None (default)."""
        if not self.mm_cfg or int(b.shape[1]) != int(a.shape[1]) or int(b.shape[3]) != 32:
            return None
        key = (tuple(a.shape), tuple(b.shape))
        if key not in self._big_pcs:
            nb, mt, kt = int(a.shape[1]), int(a.shape[2]) // 32, int(a.shape[3]) // 32
            pc = None
            pcm = int(os.environ.get("JW_MHC_PCM", "4"))  # jw: per_core_M (4 -> 16 cores; 1 -> 64 cores, same K loop)
            ibw = int(os.environ.get("JW_MHC_IBW", "2"))
            if (int(a.shape[2]), int(a.shape[3])) == (512, 1280) and (nb * mt) % pcm == 0 and kt % ibw == 0:
                g = self.device.compute_with_storage_grid_size()
                blocks = nb * mt // pcm
                gx = min(int(g.x), blocks)
                gy = (blocks + gx - 1) // gx
                if gy <= int(g.y):
                    pc = ttnn.MatmulMultiCoreReuseProgramConfig(
                        compute_with_storage_grid_size=(gx, gy),
                        in0_block_w=ibw,
                        out_subblock_h=1,
                        out_subblock_w=1,
                        per_core_M=pcm,
                        per_core_N=1,
                    )
            self._big_pcs[key] = pc
        return self._big_pcs[key]

    def _mm(self, a, b):
        if self.l1 < 3:
            return super()._mm(a, b)
        # V41_MHC_L1=3: the tiny row matmuls (Sinkhorn sums, mean square, column selects) write L1
        return ttnn.matmul(
            a, b, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=self.fp32
        )

    def _mm_big(self, a, b):
        pc = self._big_pc(a, b)
        if pc is None:
            return self._mm(a, b)
        return ttnn.matmul(
            a,
            b,
            dtype=ttnn.float32,
            memory_config=self.memory_config,
            compute_kernel_config=self.fp32,
            program_config=pc,
        )

    def _stack(self, streams: list):
        if self.l1 < 2:
            return super()._stack(streams)
        c = ttnn.concat(streams, dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)
        if _JW_BF16_STACK:
            # jw: the fused mix/collapse read the bf16 streams themselves, so the stack only feeds the row stats; bf16 ->
            # fp32 is exact, so the matmuls / square take the bf16 stack directly (fp32 outputs)
            return c
        out = ttnn.typecast(c, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(c)
        return out

    def _mix_row_stacked(self, Xf):
        if not (self.mm_cfg or self.l1):
            return super()._mix_row_stacked(Xf)
        p = self._mm_big(Xf, self.FN_STACK)
        if Xf.dtype == ttnn.float32:
            sq = ttnn.multiply(Xf, Xf, memory_config=ttnn.L1_MEMORY_CONFIG if self.l1 else self.memory_config)
        else:  # jw bf16 stack: the square in fp32 (bf16 x bf16 is exact in fp32)
            sq = ttnn.multiply(
                Xf, Xf, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG if self.l1 else self.memory_config
            )
        s_ = self._mm_big(sq, self.ONES_STACK) if self.ONES_STACK is not None else self._mm(sq, self.ONES)
        ttnn.deallocate(sq)
        part = ttnn.experimental.fast_reduce_nc(ttnn.add(p, s_), dims=[1], output=None, compute_kernel_config=self.fp32)
        part = self._tp_all_reduce(part)
        ms = self._mm(part, self.MS)
        rstd = ttnn.rsqrt(ttnn.add(ms, self.rms_eps))
        return ttnn.multiply(part, rstd, memory_config=ttnn.L1_MEMORY_CONFIG if self.l1 >= 3 else None)

    def _weighted_sum_stacked(self, weights_cols, Xf):
        if not self.l1:
            return super()._weighted_sum_stacked(weights_cols, Xf)
        w = ttnn.permute(weights_cols, (0, 3, 2, 1))  # [1, H, S_l, 1]
        prod = ttnn.multiply(Xf, w, memory_config=ttnn.L1_MEMORY_CONFIG)
        out = ttnn.experimental.fast_reduce_nc(prod, dims=[1], output=None, compute_kernel_config=self.fp32)
        ttnn.deallocate(prod)
        return out

    def mixes(self, streams: list, Xf=None):
        """``Xf`` (WS2 V41_MHC_REUSE_STACK): the caller's ``_stack(streams)``, reused (and kept: the caller frees it)."""
        assert len(streams) == HC
        if Xf is not None:
            mix = self._mix_row_stacked(Xf)
        elif self.stacked:  # PREFILL_MHC_STACKED=1: the norm-folded logit row in 5 programs instead of 5 per stream
            Xf = self._stack(streams)
            mix = self._mix_row_stacked(Xf)
            ttnn.deallocate(Xf)
        else:
            xf = [ttnn.typecast(x, ttnn.float32) for x in streams]
            mix = self._mix_row(xf)
            for x in xf:
                ttnn.deallocate(x)
        if self.host_sinkhorn:
            return self._mixes_host(mix)
        if self.fused_tail is not None:
            return self.fused_tail(mix)
        aff = ttnn.add(ttnn.multiply(mix, self.SV), self.BV)
        sig = ttnn.sigmoid(aff)
        omc = (
            self.memory_config if self.l1 >= 3 else None
        )  # V41_MHC_L1=3: rows in L1, the site's outputs written to DRAM
        pre = ttnn.add(sig, self.hc_eps, memory_config=omc)
        post = ttnn.multiply(sig, 2.0, memory_config=omc)
        E = ttnn.add(ttnn.multiply(ttnn.exp(ttnn.clamp(aff, -M.EXP_CLAMP, M.EXP_CLAMP)), self.COMB_MASK), self.ONE_COL)
        X = ttnn.div(E, self._mm(E, self.R_SOFT))
        X = ttnn.add(X, self.EPS_COMB)
        X = ttnn.div(X, self._mm(X, self.C_AUG), memory_config=omc if self.sinkhorn_iters == 1 else None)
        for i in range(self.sinkhorn_iters - 1):
            X = ttnn.div(X, self._mm(X, self.R_AUG))
            X = ttnn.div(X, self._mm(X, self.C_AUG), memory_config=omc if i == self.sinkhorn_iters - 2 else None)
        return pre, post, X

    def collapse(self, streams: list, pre_row, Xf=None):
        if os.environ.get("V41_MHC_FUSED_COLLAPSE", "0") == "1" and all(
            x.dtype == ttnn.bfloat16 for x in streams
        ):  # jw: one expansion matmul + one fused reader/FPU-mul/SFPU-add/writer program on the bf16 streams
            from . import jw_mhc_bf as JWM

            if getattr(self, "_jw_col_E", None) is None:
                self._jw_col_E = self._const(JWM.collapse_expand())
            return JWM.fused_wsum_bf(
                self.device, list(streams), pre_row, self._jw_col_E, 1, streams[0].dtype, streams[0].memory_config(), self.fp32
            )[0]
        if (
            Xf is not None
        ):  # WS2 V41_MHC_REUSE_STACK: the site's stack from ``mixes`` (same values; the caller frees it)
            w = self._select_cols(pre_row, list(range(M.PRE0, M.PRE0 + HC)))
            return ttnn.typecast(self._weighted_sum_stacked(w, Xf), streams[0].dtype)
        if (
            self.stacked
        ):  # one broadcast multiply + one stream-dim reduce instead of a slice / multiply / add per stream
            Xf = self._stack(streams)
            w = self._select_cols(pre_row, list(range(M.PRE0, M.PRE0 + HC)))
            out = ttnn.typecast(self._weighted_sum_stacked(w, Xf), streams[0].dtype)
            ttnn.deallocate(Xf)
            return out
        xf = [ttnn.typecast(x, ttnn.float32) for x in streams]
        out = ttnn.typecast(self._weighted_sum(pre_row, M.PRE0, xf), streams[0].dtype)
        for x in xf:
            ttnn.deallocate(x)
        return out

    def mix(self, streams: list, y, post_row, comb_row, Xf=None) -> list:
        """``Xf`` (WS2 V41_MHC_REUSE_X5): the site's stacked fp32 streams; the 5-slab stack of ``_mix_stacked`` is then
        concat([Xf, fp32(y)]) -- the same values as typecast(concat(streams + [y])), so the same sums. The caller frees Xf.
        """
        if (
            os.environ.get("V41_MHC_FUSED_MIX", "0") == "1"
            and y.dtype == ttnn.bfloat16
            and all(x.dtype == ttnn.bfloat16 for x in streams)
        ):
            # jw: one expansion matmul + one fused reader/SFPU/writer program (fp32 math, bf16 out)
            from . import jw_mhc_bf as JWM

            if getattr(self, "_jw_mix_E", None) is None:
                self._jw_mix_E = self._const(JWM.mix_expand())
            rows = ttnn.concat([comb_row, post_row], dim=3)
            out = JWM.fused_wsum_bf(
                self.device, list(streams) + [y], rows, self._jw_mix_E, HC, streams[0].dtype,
                streams[0].memory_config(), self.fp32,
            )
            ttnn.deallocate(rows)
            return out
        if Xf is None or not self.stacked:
            return super().mix(streams, y, post_row, comb_row)
        yf = ttnn.typecast(y, ttnn.float32)
        X5 = ttnn.concat([Xf, yf], dim=1)  # [1, H+1, S_l, D_l] fp32
        ttnn.deallocate(yf)
        rows = ttnn.concat([comb_row, post_row], dim=3)
        cols = []
        for k in range(HC):
            cols += [M.comb_index(j, k) for j in range(HC)] + [M.ROW + M.POST0 + k]
        W = self._select_cols(rows, cols)
        out = []
        for k in range(HC):
            wk = ttnn.slice(W, [0, 0, 0, k * (HC + 1)], [1, 1, W.shape[2], (k + 1) * (HC + 1)])
            acc = self._weighted_sum_stacked(wk, X5)
            out.append(ttnn.typecast(acc, streams[0].dtype))
            ttnn.deallocate(acc)
        ttnn.deallocate(X5)
        return out


def identity_pre_row(mesh_device, seq_local: int, sp_axis: int = 0):
    """Layer 0's ``pre_mix`` (``make_identity_pre_mix``): column 0 = 1, as an fp32 [1, 1, S_l, 32] row per chip."""
    row = torch.zeros(1, 1, seq_local, M.ROW)
    row[..., M.PRE0] = 1.0
    return ttnn.from_torch(
        row,
        device=mesh_device,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def build_v41_attention(mesh_device, cfg, layer: int, w: dict, rotary_emb, *, sources: dict, **kw):
    """``sources``: {layer: module} of the KV sources built so far (a consumer attends to its source's entries)."""
    r = cfg.role(layer)
    if r.mode == "swa":
        return V41SWA.from_weights(mesh_device, cfg, layer, w, rotary_emb, **kw)
    if (
        r.mode == "full"
    ):  # 2 / 8 / 14 (ratio 2), and layer 20 (ratio 1) when the prefill builds the decoder (DS41F-0073)
        return V41CSA.from_weights(mesh_device, cfg, layer, w, rotary_emb, **kw)
    if r.mode == "reindex":  # decoder 24 / 28 / 32 / 36: its own indexer over layer 20's keys (DS41F-0073)
        return V41CSAReindex.from_weights(mesh_device, cfg, layer, w, rotary_emb, source=sources[r.kv_source], **kw)
    assert r.mode == "reuse", f"layer {layer}: unknown attention mode {r.mode}"
    # the INDEX source's shared (= the KV source itself in the encoder; layer 20 or the latest Reindex layer in the decoder)
    return V41CSAConsumer.from_weights(mesh_device, cfg, layer, w, rotary_emb, source=sources[r.index_source], **kw)


class V41PrefillBlock(LightweightModule):
    def __init__(
        self,
        mesh_device,
        cfg,
        layer: int,
        w: dict,
        *,
        rotary_emb,
        seq_len_per_chip: int,
        sources: dict,
        ck=None,
        sp_axis: int = 0,
        tp_axis: int = 1,
        topology=ttnn.Topology.Linear,
        num_links: int = 2,
        weight_cache_path=None,
        load_routed_from_cache: bool = False,
        expert_dtype=None,
    ):
        super().__init__()
        self.mesh_device, self.cfg, self.layer = mesh_device, cfg, int(layer)
        self.sp_axis, self.tp_axis = sp_axis, tp_axis
        D = cfg.dim
        hc = dict(
            hidden=D,
            rms_eps=cfg.norm_eps,
            hc_eps=cfg.hc_eps,
            sinkhorn_iters=cfg.hc_sinkhorn_iters,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
        )
        self.attn_hc = V41HyperConnection(
            mesh_device, fn=w["hc_attn_fn"], base=w["hc_attn_base"], scale=w["hc_attn_scale"], **hc
        )
        self.ffn_hc = V41HyperConnection(
            mesh_device, fn=w["hc_ffn_fn"], base=w["hc_ffn_base"], scale=w["hc_ffn_scale"], **hc
        )

        def norm(name):
            return TtDistributedRmsNorm(
                mesh_device=mesh_device,
                emb_dim=D,
                epsilon=cfg.norm_eps,
                torch_weight=w[f"{name}.weight"].float(),
                cluster_axis=tp_axis,
                num_links=num_links,
                topology=topology,
                weight_cache_path=weight_cache_path,
                cache_name_prefix=f"v41_layer_{layer}.{name}",
            )

        self.attn_norm, self.ffn_norm = norm("attn_norm"), norm("ffn_norm")
        self.attn = build_v41_attention(
            mesh_device,
            cfg,
            layer,
            w,
            rotary_emb,
            sources=sources,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            topology=topology,
            weight_cache_path=weight_cache_path,
        )
        if cfg.role(layer).mode in ("full", "reindex"):
            sources[self.layer] = self.attn
        self.moe = build_v41_moe(
            mesh_device,
            cfg,
            layer,
            w,
            seq_len_per_chip=seq_len_per_chip,
            ck=ck,
            num_links=num_links,
            topology=topology,
            weight_cache_path=weight_cache_path,
            load_routed_from_cache=load_routed_from_cache,
            routed_expert_weights_dtype=expert_dtype,
        )
        self.state = None  # the CURRENT slot's attention state (use_slot)
        self.states: dict = {}
        self._islands = None  # (A, B, S_in, pre_in, y_buf) once enable_trace_islands ran

    def alloc_state(self, max_seq_len: int, chunk_tokens: int, slot: int = 0):
        # DS41F-0068: a CSA state carries its slot -- TtCSA keys the shared score mask (path A3) by it, and slots hold
        # different entry counts (the default slot 0 made every slot share one mask)
        kw = dict(slot=slot) if isinstance(self.attn, (V41CSA, V41CSAConsumer, V41CSAReindex)) else {}
        self.states[slot] = self.attn.alloc_state(max_seq_len, chunk_tokens=chunk_tokens, **kw)
        self.states[slot].slot = int(slot)  # every kind: the block picks this slot's attention islands by it
        if self.state is None:
            self.state = self.states[slot]
        return self.states[slot]

    def use_slot(self, slot: int) -> None:
        self.state = self.states[slot]

    def forward(self, streams: list, pre_row, *, real_len: int, on_hidden: Optional[callable] = None, prof=None):
        """-> (streams, ffn_pre_row). ``on_hidden(name, tensor)`` (debug) sees the attention / MoE outputs. ``prof(name)``
        (V41_PREFILL_PROFILE, ``prefill.PhaseProfile``) closes a timed phase."""
        assert len(streams) == HC
        mark = prof if prof is not None else (lambda name: None)
        S_l, D_l = streams[0].shape[2], streams[0].shape[3]
        Xa = self._site_stack(self.attn_hc, streams)
        attn_pre, attn_post, attn_comb = self.attn_hc.mixes(streams, Xf=Xa)
        h = self.attn_norm(self.attn_hc.collapse(streams, pre_row, Xf=Xa))
        Xa = self._drop_unless_x5(Xa)
        mark("hc.attn")
        y = self.attn(h, seq_len_actual=real_len, state=self.state)
        ttnn.deallocate(h)
        mark(f"attn.{type(self.attn).__name__}")
        if on_hidden is not None:
            on_hidden(f"{self.layer}:attn.y", y)
        streams = self.attn_hc.mix(streams, y, attn_post, attn_comb, Xf=Xa)
        if Xa is not None:
            ttnn.deallocate(Xa)
        ttnn.deallocate(y)
        mark("hc.mix")

        Xb = self._site_stack(self.ffn_hc, streams)
        ffn_pre, ffn_post, ffn_comb = self.ffn_hc.mixes(streams, Xf=Xb)
        h = self.ffn_norm(self.ffn_hc.collapse(streams, attn_pre, Xf=Xb))
        Xb = self._drop_unless_x5(Xb)
        h3 = ttnn.reshape(h, [1, S_l, D_l])
        mark("hc.ffn")
        moe_out, _ = self.moe(h3, actual_isl=real_len, actual_start=0)
        moe_out = ttnn.reshape(moe_out, [1, 1, S_l, D_l])
        mark("moe")
        if on_hidden is not None:
            on_hidden(f"{self.layer}:moe.out", moe_out)
        streams = self.ffn_hc.mix(streams, moe_out, ffn_post, ffn_comb, Xf=Xb)
        if Xb is not None:
            ttnn.deallocate(Xb)
        ttnn.deallocate(moe_out)
        mark("hc.mix")
        return streams, ffn_pre

    @staticmethod
    def _site_stack(hc, streams: list):
        """WS2 V41_MHC_REUSE_STACK: the site's one fp32 stack of its streams (None: every call stacks for itself)."""
        return hc._stack(streams) if REUSE_STACK and hc.stacked else None

    @staticmethod
    def _drop_unless_x5(Xf):
        """After mixes + collapse: keep the stack for the hc_post only with V41_MHC_REUSE_X5."""
        if Xf is not None and not REUSE_X5:
            ttnn.deallocate(Xf)
            return None
        return Xf

    def kv_only(self, streams: list, pre_row, *, real_len: int) -> None:
        """DS41F-0073 marked decoder chunks (V41_PREFILL_DECODER_MARKED): layer 20 on a chunk that does not run the decoder --
        what the default prefill's KV-only layer computes (``V41Prefill._chunk``: collapse + attn norm + ``kv_only``), from
        this block's own modules (the same weights) into this block's state, and its path-A slab entry rows. The streams are
        left to the caller (nothing after layer 20 reads them on such a chunk)."""
        h = self.attn_norm(self.attn_hc.collapse(streams, pre_row))
        self.attn.kv_only(h, seq_len_actual=real_len, state=self.state, slab=True)
        ttnn.deallocate(h)

    def kv_only_islands(self, streams: list, pre_row, *, real_len: int, owned: bool, owned_pre: bool = False) -> None:
        """``kv_only`` on the captured islands: copy the inputs in and replay island A only (mixes + collapse + attn norm; its
        h is a persistent output, read here and never freed), then ``kv_only`` eagerly. Island B (the attention mix, MoE)
        is not replayed: no state of it outlives a replay, and nothing reads its outputs on such a chunk."""
        A, _B, S_in, pre_in, _y = self._islands
        assert 0 < real_len <= self._island_chunk, (real_len, self._island_chunk)
        for dst, src in zip(S_in, streams):
            copy_into(dst, src)
        copy_into(pre_in, pre_row)
        if owned:
            for t in streams:
                ttnn.deallocate(t)
        if owned_pre:
            ttnn.deallocate(pre_row)
        h = A.replay()[3]  # (pre, post, comb, h[, the V41_MHC_REUSE_X5 stack])
        self.attn.kv_only(h, seq_len_actual=real_len, state=self.state, slab=True)

    # ---- trace islands (V41_PREFILL_ISLANDS, DS41F-0037 C-P1; V4-Flash's DS4F-0246/0247 pattern) ---------------------------
    # The eager prefill is host-issue bound and the mHC sites + MoE are ~60% of its programs and know nothing about the
    # chunk position: island A = attn mixes + collapse + attn norm, island B = attn mix + ffn mixes + collapse + ffn norm +
    # MoE + ffn mix, both captured once (full chunks) and replayed every chunk; the attention between them stays eager.
    # Rules (v4/trace_island.py): inputs are block-owned persistent buffers fed by ttnn.copy; outputs are persistent; no
    # eager tensor may live across a replay (the CSA source's selection mask goes through persistent buffers, attention.py);
    # every lazily cached constant must exist before the capture (the runtime captures after its warm-all).
    # the islands' bodies (A, B), shared by the per-layer islands and the WS4 super-islands (V41_PREFILL_SUPER_ISLANDS): the
    # same ops in the same order either way
    def _ops_a(self, s: list, pre):
        """(attn_pre, attn_post, attn_comb, h, Xa): Xa = the site's fp32 stack kept for island B's hc_post only with
        V41_MHC_REUSE_X5 (else None). WS2's levers (REUSE_STACK, MM_CFG, L1, FUSED_TAIL) act inside mixes / collapse."""
        Xa = self._site_stack(self.attn_hc, s)
        attn_pre, attn_post, attn_comb = self.attn_hc.mixes(s, Xf=Xa)
        h = self.attn_norm(self.attn_hc.collapse(s, pre, Xf=Xa))
        Xa = self._drop_unless_x5(Xa)
        return attn_pre, attn_post, attn_comb, h, Xa

    def _ops_b(self, s: list, y, attn_pre, attn_post, attn_comb, chunk_tokens: int, Xa_in=None, free_xa: bool = False):
        """``Xa_in``: island A's X5 stack (V41_MHC_REUSE_X5); an island's persistent input is read, never freed
        (free_xa False); inside one super-island capture it is a temporary (free_xa True)."""
        S_l, D_l = int(s[0].shape[2]), int(s[0].shape[3])
        streams2 = self.attn_hc.mix(s, y, attn_post, attn_comb, Xf=Xa_in)
        if free_xa and Xa_in is not None:
            ttnn.deallocate(Xa_in)
        Xb = self._site_stack(self.ffn_hc, streams2)
        ffn_pre, ffn_post, ffn_comb = self.ffn_hc.mixes(streams2, Xf=Xb)
        hh = self.ffn_norm(self.ffn_hc.collapse(streams2, attn_pre, Xf=Xb))
        Xb = self._drop_unless_x5(Xb)
        moe_out, _ = self.moe(ttnn.reshape(hh, [1, S_l, D_l]), actual_isl=chunk_tokens, actual_start=0)
        moe_out = ttnn.reshape(moe_out, [1, 1, S_l, D_l])
        out = self.ffn_hc.mix(streams2, moe_out, ffn_post, ffn_comb, Xf=Xb)
        if Xb is not None:
            ttnn.deallocate(Xb)
        ttnn.deallocate(moe_out)
        for t in streams2:
            ttnn.deallocate(t)
        return tuple(out) + (ffn_pre,)

    def super_consumer_ops(self, s: list, pre, chunk_tokens: int):
        """WS4 super-island body of a CSA consumer block on a FULL traced chunk: island A, then the consumer's A1c / glue / A2c
        / carry exactly as ``_attn_traced`` replays them (the consumer's glue writes the source's slab at FIXED rows: [0, S)
        and S + cap), the attention output cast as ``forward_islands`` casts it into y_buf, then island B -- with the
        previous block's outputs read in place (no copy-in). Host-side counters stay with the caller (``super_after``).
        """
        attn, state = self.attn, self.state
        slot = int(getattr(state, "slot", 0))
        _A1, _A2, kw = self._attn_islands[slot]
        attn_pre, attn_post, attn_comb, h, Xa = self._ops_a(s, pre)
        outs = attn.forward_pre(h, state, chunk_tokens)
        attn.glue_chunk(state, outs, chunk_tokens, None, src_state=kw["src_state"])
        (y,) = attn.forward_attn(h, outs, state, chunk_tokens, **kw)
        ttnn.copy(outs[2], state.sliding_carry)  # _a3_carry on a full chunk (A1's next carry)
        y_buf = self._islands[4]
        if y.dtype != y_buf.dtype:
            y = ttnn.typecast(y, y_buf.dtype)
        return self._ops_b(s, y, attn_pre, attn_post, attn_comb, int(chunk_tokens), Xa_in=Xa, free_xa=True)

    def super_eligible(self, real_len: int) -> bool:
        """This consumer block can run inside a super-island this chunk: a full chunk on its attention islands (not chunk 0),
        the MoE padding config at the full chunk, and its source on its A3 islands this chunk."""
        if not isinstance(self.attn, V41CSAConsumer) or not self._attn_islands_enabled() or self._islands is None:
            return False
        if int(real_len) != self._island_chunk or self._moe_pc_len != self._island_chunk:
            return False
        if int(self.state.kv_actual) == 0 or not self.attn.trace_ready(self.state):
            return False
        return self.attn.source.shared.get("path") == "A3"

    def super_before(self, real_len: int) -> None:
        """Host-side, before the super-island replays: this block's position scalar (``prepare_chunk``)."""
        self.attn.prepare_chunk(self.state, real_len)

    def super_after(self, real_len: int) -> None:
        """Host-side, after the super-island replays: ``epilogue_chunk``'s counters (its carry copy is in the island)."""
        sh = self.attn.source.shared
        assert sh.get("path") == "A3", "a traced consumer chunk needs its source's traced chunk first"
        self.state.kv_actual += int(real_len)
        self.state.entry_count = sh["entry_count"]

    def enable_trace_islands(self, streams: list, pre_row, chunk_tokens: int):
        """Capture A and B with ``streams`` / ``pre_row`` as shape templates (their contents do not matter) ->
        (out_streams, ffn_pre): B's persistent outputs, which serve as the next block's templates."""
        assert self._islands is None, "islands already enabled"
        # Ragged chunks (DS41F-0037 10-11): inside the islands only the MoE depends on the real length -- its padding config
        # (per SP shard [real tokens, pad side]) sentinel-marks the pad rows in the gate's top-k and bounds the dispatch.
        # Island B captures the gate's memoized FULL-chunk config tensor (cached by the warm-up, before any capture); a
        # ragged replay rewrites that tensor's CONTENT in place and the next full replay restores it, so the captured
        # program is exactly the full-chunk one. (TtMoe's device-built metadata config inside the islands broke the export
        # even on full chunks, 02:40 -- not used.)
        g = self.moe.gate
        assert not g.is_balanced, "ragged islands assume the sequential SP layout"
        self._moe_pc = g.build_padding_config(int(chunk_tokens), "right", 0)
        assert (
            g._padding_config_cache.get((int(chunk_tokens), "right", 0)) is self._moe_pc
        ), "full-chunk config not cached"
        self._moe_pc_len = int(chunk_tokens)
        S_in = [ttnn.clone(t) for t in streams]
        pre_in = ttnn.clone(pre_row)
        S_l, D_l = int(streams[0].shape[2]), int(streams[0].shape[3])

        def island_a(*args):
            o = self._ops_a(list(args[:HC]), args[HC])  # WS2 mHC levers inside (shared with the WS4 super-islands)
            return o[:4] + ((o[4],) if o[4] is not None else ())  # V41_MHC_REUSE_X5: a 5th persistent output for B

        A = TraceIsland(self.mesh_device, island_a, S_in + [pre_in], name=f"v41.L{self.layer}.A")
        outs_a = A.capture()
        attn_pre, attn_post, attn_comb, h = outs_a[:4]
        Xa_out = outs_a[4] if len(outs_a) > 4 else None
        self._capture_attn_islands(h, int(chunk_tokens))
        y_buf = ttnn.clone(h)  # the attention output has the stream shape (o-proj back to D_l)

        def island_b(*args):
            Xa_in = args[HC + 1] if len(args) > HC + 1 else None  # island A's persistent stack: read, never freed
            return self._ops_b(
                list(args[:HC]), args[HC], attn_pre, attn_post, attn_comb, int(chunk_tokens), Xa_in=Xa_in
            )

        b_in = S_in + [y_buf] + ([Xa_out] if Xa_out is not None else [])
        B = TraceIsland(self.mesh_device, island_b, b_in, moe=self.moe, name=f"v41.L{self.layer}.B")
        outs = B.capture()
        self._islands = (A, B, S_in, pre_in, y_buf)
        self._island_chunk = int(chunk_tokens)
        return list(outs[:HC]), outs[HC]

    def forward_islands(
        self, streams: list, pre_row, *, real_len: int, owned: bool, owned_pre: bool = False, moe_drop: int = 0
    ):
        """The traced forward: copy the inputs in, replay A, run the attention eagerly, replay B. ``owned`` /
        ``owned_pre``: the streams / the pre row are eager tensors of the caller's, freed after the copy -- never a
        previous island's persistent outputs (an Engram layer gets eager streams but the previous block's persistent pre
        row: freeing that one freed block L-1's island-B output, 19:23)."""
        A, B, S_in, pre_in, y_buf = self._islands
        assert 0 < real_len <= self._island_chunk, (real_len, self._island_chunk)
        # a ragged chunk, or the full one after it: the MoE's per-shard real-token counts. WS9 DEC_CONE (``moe_drop`` > 0): the
        # SP shards wholly before row ``moe_drop`` count 0 real tokens too (the key is then (real_len, shards dropped))
        s_l = int(self.moe.gate.config.sp_dim)
        n_drop = int(moe_drop) // s_l if moe_drop else 0
        key = int(real_len) if n_drop == 0 else (int(real_len), n_drop)
        if key != self._moe_pc_len:
            ttnn.copy_host_to_device_tensor(self._padding_rows_host(real_len, n_drop), self._moe_pc)
            self._moe_pc_len = key
        for dst, src in zip(S_in, streams):
            copy_into(dst, src)
        copy_into(pre_in, pre_row)
        if owned:
            for t in streams:
                ttnn.deallocate(t)
        if owned_pre:
            ttnn.deallocate(pre_row)
        if HP.ON:
            HP.mark("blk.copy_in")
        self._jw_a2a_probe("before blockA")
        h = A.replay()[3]  # (pre, post, comb, h[, the V41_MHC_REUSE_X5 stack])
        self._jw_t("blockA")
        if HP.ON:
            HP.mark("blk.A")
        _jw_kv0 = int(self.state.kv_actual) == 0
        _hd = os.environ.get("JW_C0_HDUMP", "")
        if _hd and _jw_kv0 and _hd.split(":")[0] == str(self.layer):
            import torch as _t
            _t.save([d.cpu().to_torch() for d in ttnn.get_device_tensors(h)], _hd.split(":", 1)[1])
            logger.warning(f"[jw hdump] L{self.layer} chunk-0 attention input saved")
        traced = self._attn_islands_for(real_len)
        if traced is not None:
            y = self._attn_traced(h, real_len, *traced)  # A2's persistent output: copied, never freed
            if y.dtype != y_buf.dtype:
                y = ttnn.typecast(y, y_buf.dtype)
                copy_into(y_buf, y)
                ttnn.deallocate(y)
            else:
                copy_into(y_buf, y)
        else:
            _alt = os.environ.get("JW_SWA_A2A_ALT", "0") == "1"
            if _alt:
                self.attn._jw_eager = True
            try:
                y = self.attn(h, seq_len_actual=real_len, state=self.state)
            finally:
                if _alt:
                    self.attn._jw_eager = False
            if HP.ON:
                HP.mark("attn.eager")
            if y.dtype != y_buf.dtype:
                y2 = ttnn.typecast(y, y_buf.dtype)
                ttnn.deallocate(y)
                y = y2
            copy_into(y_buf, y)
            ttnn.deallocate(y)
        if HP.ON:
            HP.mark("blk.ycopy")
        _yd = os.environ.get("JW_C0_YDUMP", "")
        if _yd and _jw_kv0 and _yd.split(":")[0] == str(self.layer):
            import torch as _t
            _t.save([d.cpu().to_torch() for d in ttnn.get_device_tensors(y_buf)], _yd.split(":", 1)[1])
            logger.warning(f"[jw ydump] L{self.layer} chunk-0 attention output saved to {_yd.split(':', 1)[1]}")
        self._jw_a2a_probe("before blockB")
        outs = B.replay()
        self._jw_t("blockB")
        self._jw_a2a_probe("after blockB")
        if HP.ON:
            HP.mark("blk.B")
        return list(outs[:HC]), outs[HC]

    # ---- DS41F-0068: path A3, the CSA attention as two trace islands per slot (V4-Flash DS4F-0246 / 0300, tt/v4/block.py) ----
    # A1 = stems + compressor / index keys (+ SP gather, carry, slab-ready copies), A2 = scorer + top-k (sources) + the sparse
    # gather + o-proj, eager glue (cache / slab / score-mask writes) and epilogue (counters, carry) between and after. Sources
    # get extra A2 islands per capacity bucket (the scorer over the first kv_b key columns, DS4F-0300). Every full path-A chunk
    # (kv_actual >= window + top-k worth of entries) replays them; chunk 0 (path B) and a ragged final chunk stay eager.
    def _capture_attn_islands(self, h, chunk_tokens: int) -> None:
        self._attn_islands, self._a2_buckets, self._a2c0 = {}, {}, {}
        attn = self.attn
        # the CSA sources and their consumers only: V41SWA inherits TtHCA's traceable() (True by default) and its A2 builds
        # V4-Flash's contract export ring -- layers 0 / 1 (~65 ms of a chunk, DS41F-0037 10-11 profile) stay eager for now
        # DS41F-0068: the CSA sources and their consumers, and (PREFILL_V41_A3_SWA) the sliding-window layers 0 / 1 -- V41SWA runs
        # TtHCA's A1 (stems) and a V4.1 A2 (window SDPA + o-proj, no V4-Flash contract export ring)
        kind = (
            "src"
            if isinstance(attn, V41CSA)
            else "con"
            if isinstance(attn, V41CSAConsumer)
            else "swa"
            if isinstance(attn, V41SWA)
            else "rdx"  # jw: JW_A3_REINDEX
            if isinstance(attn, V41CSAReindex)
            else None
        )
        if kind is None or not attn.traceable():
            return
        is_source = kind == "src"
        rate = attn.compressor.compress_rate if attn.compressor is not None else 1
        S_l = int(h.shape[2])
        if is_source or kind == "rdx":
            attn._a3_states, attn._a3_out = {}, {}
        for slot, state in self.states.items():
            # warm + capture at a valid position just past chunk 0: the runtime captures after its warm-all, whose counters can
            # sit at the capacity (an entries write past the cache). The request's reset puts the counters and the score mask back.
            saved = (state.kv_actual, state.entry_count, getattr(state, "mask_zeroed_upto", None))
            state.kv_actual, state.entry_count = int(chunk_tokens), int(chunk_tokens) // rate
            kw = {}
            if is_source:
                state.mask_zeroed_upto = 0
            elif kind == "con":
                src_state, src_out = attn.source._a3_states[slot], attn.source._a3_out[slot]
                kw = dict(src_idx=src_out[1], src_state=src_state)
            elif kind == "rdx":
                kw = dict(src_state=attn.source._a3_states[slot])
            glue_kw = dict(src_state=kw["src_state"]) if "src_state" in kw else {}
            # eager warm (compiles every program, buckets included) BEFORE any capture of this phase
            attn.prepare_chunk(state, chunk_tokens)
            warm = attn.forward_pre(h, state, chunk_tokens)
            attn.glue_chunk(state, warm, chunk_tokens, None, **glue_kw)
            a2_warm = list(attn.forward_attn(h, warm, state, chunk_tokens, **kw))
            buckets = attn.capacity_buckets(state, S_l) if is_source else []
            for kv_b in buckets:
                for dst, t in zip(a2_warm, attn.forward_attn(h, warm, state, chunk_tokens, kv_bucket=kv_b)):
                    copy_into(dst, t)
                    ttnn.deallocate(t)
            # DS41F-0073 (PREFILL_V41_A3_CHUNK0): chunk 0's A2 variant -- compiled and its repack constants built here, before
            # any capture; a source's chunk 0 scores the smallest capacity bucket (its live columns fit it)
            chunk0 = bool(getattr(attn, "supports_chunk0_island", False))
            c0_kw = dict(kw, chunk0=True)
            if is_source and buckets:
                c0_kw["kv_bucket"] = buckets[0]
            _alt = os.environ.get("JW_C0_ALT_TRACE", "0") == "1"
            if chunk0:
                attn._jw_eager = _alt
                try:
                    for dst, t in zip(a2_warm, attn.forward_attn(h, warm, state, chunk_tokens, **c0_kw)):
                        copy_into(dst, t)
                        ttnn.deallocate(t)
                finally:
                    attn._jw_eager = False
            for t in a2_warm + list(warm):
                if t is not None:  # the SWA phases carry None for entries / mask
                    ttnn.deallocate(t)
            attn.prepare_chunk(state, chunk_tokens)
            A1 = TraceIsland(
                self.mesh_device,
                lambda hh, _st=state: attn.forward_pre(hh, _st, chunk_tokens),
                [h],
                name=f"v41.L{self.layer}.A1.slot{slot}",
            )
            outs = A1.capture()
            attn.glue_chunk(state, outs, chunk_tokens, None, **glue_kw)
            A2 = TraceIsland(
                self.mesh_device,
                lambda _o=outs, _st=state, _kw=kw: attn.forward_attn(h, _o, _st, chunk_tokens, **_kw),
                [],
                name=f"v41.L{self.layer}.A2.slot{slot}",
            )
            a2_out = A2.capture()
            bucket_islands = []
            for kv_b in buckets:
                # a bucket island writes the FULL island's persistent outputs (one output set per layer and slot, whichever
                # island ran; the consumers' A2c islands read the top-k there): its own results are capture intermediates

                def _bucket_fn(_o=outs, _st=state, _b=kv_b, _dst=a2_out):
                    for dst, t in zip(_dst, attn.forward_attn(h, _o, _st, chunk_tokens, kv_bucket=_b)):
                        copy_into(dst, t)
                        ttnn.deallocate(t)
                    return _dst

                isl = TraceIsland(self.mesh_device, _bucket_fn, [], name=f"v41.L{self.layer}.A2b{kv_b}.slot{slot}")
                isl.capture()
                bucket_islands.append((kv_b, isl))
            self._a2_buckets[slot] = bucket_islands
            if chunk0:
                # writes the FULL island's persistent outputs, as a bucket island does (the consumers' A2c0 read the
                # source's chunk-0 top-k there)

                def _c0_fn(_o=outs, _st=state, _kw=c0_kw, _dst=a2_out, _a=_alt):
                    attn._jw_eager = _a  # jw JW_C0_ALT_TRACE: the chunk-0 island on its own all-to-all programs
                    try:
                        for dst, t in zip(_dst, attn.forward_attn(h, _o, _st, chunk_tokens, **_kw)):
                            copy_into(dst, t)
                            ttnn.deallocate(t)
                    finally:
                        attn._jw_eager = False
                    return _dst

                A2c0 = TraceIsland(self.mesh_device, _c0_fn, [], name=f"v41.L{self.layer}.A2c0.slot{slot}")
                A2c0.capture()
                self._a2c0[slot] = A2c0
                if os.environ.get("JW_C0_TEST", "0") == "1":  # jw debug: replay the fresh A2c0 once at the capture state
                    from loguru import logger as _jl
                    ttnn.synchronize_device(self.mesh_device)
                    _jl.info(f"[jw c0t] L{self.layer} capture-time: A2 replay ...")
                    A2.replay()
                    ttnn.synchronize_device(self.mesh_device)
                    _jl.info(f"[jw c0t] L{self.layer} capture-time: A2 ok; A2c0 replay ...")
                    A2c0.replay()
                    ttnn.synchronize_device(self.mesh_device)
                    _jl.info(f"[jw c0t] L{self.layer} capture-time: A2c0 ok")
            self._attn_islands[slot] = (A1, A2, kw)
            if is_source:
                attn._a3_states[slot], attn._a3_out[slot] = state, a2_out
            elif kind == "rdx":  # jw: its consumers read the source's state (slab) and THIS layer's top-k
                attn._a3_states[slot], attn._a3_out[slot] = kw["src_state"], a2_out
            state.kv_actual, state.entry_count = saved[0], saved[1]
            if saved[2] is not None:
                state.mask_zeroed_upto = saved[2]
        from loguru import logger

        logger.info(
            f"[v41 a3] layer {self.layer} ({type(attn).__name__}): attention islands A1 + A2 for slots "
            f"{sorted(self._attn_islands)}"
            + (f", A2 buckets {[b for b, _ in self._a2_buckets[0]]}" if is_source else "")
        )

    def _attn_islands_enabled(self) -> bool:
        return bool(getattr(self, "_attn_islands", None))

    def _attn_islands_for(self, real_len: int):
        """(A1, A2, kwargs) when this chunk's attention replays its islands, else None (eager)."""
        isl = getattr(self, "_attn_islands", None)
        if not isl:
            return None
        slot = int(getattr(self.state, "slot", 0))
        c0 = (getattr(self, "_a2c0", None) or {}).get(slot)
        if c0 is not None and int(self.state.kv_actual) == 0:
            # DS41F-0073: chunk 0 (a full one, or the whole of a prompt shorter than a chunk) on its A2c0 island
            if int(real_len) != self._island_chunk and not (
                A3_RAGGED and int(real_len) % 128 == 0 and int(real_len) >= self.attn.sliding_window
            ):
                return None
            _types = [t for t in os.environ.get("JW_C0_EAGER_TYPES", "").split(",") if t]
            if _types and type(self.attn).__name__ not in _types:
                return None  # jw: this class runs chunk 0 on path B (bisecting the eager chunk-0 A2)
            if int(self.layer) > int(os.environ.get("JW_C0_EAGER_MAXL", "999")):
                return None  # jw: layers past this run chunk 0 on path B (16K chunks: the ratio-1 decoder sources mis-select)
            if (
                (os.environ.get("JW_C0_EAGER_A2", "0") == "1" or os.environ.get("JW_C0_ALT_TRACE", "0") == "1")
                and getattr(self, "_jw_c0_single", False)
                and os.environ.get("JW_C0_NOGUARD", "1") != "1"
                and int(self.layer) > int(os.environ.get("JW_C0_SINGLE_MAXL", "23"))
            ):
                # jw: a single-chunk prompt runs chunk 0 on path B from the first Reindex layer (24) on: there the sparse
                # chunk 0 mis-computes when chunk 0 is also the last chunk (cause unknown; layers 0-23 are accurate)
                return None
            if os.environ.get("JW_C0_EAGER_A2", "0") == "1":
                # jw: the chunk-0 A2 eagerly (see _attn_traced); a source scores its smallest capacity bucket, as A2c0 does
                c0_kw = dict(isl[slot][2], chunk0=True)
                bks = self._a2_buckets.get(slot, ())
                if bks and getattr(self.attn, "_a3_out", None) is not None and "src_state" not in c0_kw:
                    c0_kw["kv_bucket"] = bks[0][0]
                if (
                    os.environ.get("JW_C0_RDX_BUCKET", "0") == "1"
                    and type(self.attn).__name__ == "V41CSAReindex"
                    and "src_state" in c0_kw
                ):
                    _src = self.attn.source
                    _sb = _src.capacity_buckets(c0_kw["src_state"], int(self._island_chunk) // int(self.mesh_device.shape[0]))
                    if _sb:
                        c0_kw["kv_bucket"] = _sb[0]
                if str(self.layer) in os.environ.get("JW_C0_IDXCHK", "").split(","):
                    _st = c0_kw.get("src_state", self.state)
                    logger.warning(f"[jw idxchk] L{self.layer} c0 kv_bucket {c0_kw.get('kv_bucket')} index_k "
                                   f"{tuple(_st.index_k.shape) if getattr(_st, 'index_k', None) is not None else None}")
                return isl[slot][0], ("EAGER", isl[slot][1], c0_kw), isl[slot][2]
            return isl[slot][0], c0, isl[slot][2]
        if not self.attn.trace_ready(self.state):
            return None
        if int(real_len) != self._island_chunk:
            # DS41F-0068: a ragged FINAL chunk replays the full-chunk islands too (the attention is causal: no real row reads a
            # pad row; the cut mask hides pad-derived entries from real rows; the epilogue takes the carry at the real length).
            # The export's hand-over boundary is 128-aligned (kv_export._carry_ring_block), so real_len is too.
            if not (A3_RAGGED and int(real_len) % 128 == 0 and int(real_len) >= self.attn.sliding_window):
                return None
        slot = int(getattr(self.state, "slot", 0))
        A1, A2, kw = isl[slot]
        for kv_b, b in self._a2_buckets.get(slot, ()):
            # DS4F-0300: the smallest capacity bucket whose scorer width holds this chunk's live columns
            if self.attn.bucket_need(self.state, self._island_chunk) <= kv_b:
                A2 = b
                break
        return A1, A2, kw

    def _jw_t(self, step):
        # jw debug (JW_C0_TRACE=1): drain the device after each traced step and log it -- the last line before a hang names it
        if os.environ.get("JW_C0_TRACE", "0") == "1":
            ttnn.synchronize_device(self.mesh_device)
            logger.info(f"[jw c0t] L{self.layer} {type(self.attn).__name__} kv={int(self.state.kv_actual)} {step} done")

    def _jw_a2a_probe(self, tag):
        # jw debug (JW_C0_PROBE=1): a head->seq all-to-all of a fresh zeros tensor with the q island output's spec, synced
        # and logged -- the last probe that completes brackets the step that breaks the collective at a real chunk 0
        if os.environ.get("JW_C0_PROBE", "0") != "1":
            return
        # JW_C0_PROBE_KV=<n>: probe the chunk whose kv_actual == n (default 0 = chunk 0; e.g. 4096 = the first later chunk)
        if os.environ.get("JW_C0_PROBE_ANY", "0") != "1" and int(self.state.kv_actual) != int(os.environ.get("JW_C0_PROBE_KV", "0")):
            return
        if type(self.attn).__name__ != "V41CSA" and os.environ.get("JW_C0_PROBE_ALL", "0") != "1":
            return
        # JW_C0_PROBE_FRESH=1: first a brand-new all-to-all program (a shape no island uses: D=256) -- if that hangs too, the
        # fabric / device state is broken, not one cached program's semaphores
        dims = ([256] if os.environ.get("JW_C0_PROBE_FRESH", "0") == "1" else []) + [512]
        for d in dims:
            z = ttnn.zeros([1, 16, int(self._island_chunk) // 8, d], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.synchronize_device(self.mesh_device)
            logger.warning(f"[jw probe] L{self.layer} {tag}: a2a D={d} ...")
            t = ttnn.experimental.all_to_all_async_generic(z, in_dim=1, out_dim=2, num_links=self.attn.ccl_num_links,
                                                           memory_config=ttnn.DRAM_MEMORY_CONFIG, cluster_axis=self.attn.tp_axis)
            ttnn.synchronize_device(self.mesh_device)
            logger.warning(f"[jw probe] L{self.layer} {tag}: a2a D={d} OK")
            ttnn.deallocate(t)
            ttnn.deallocate(z)

    def _attn_traced(self, h, real_len: int, A1, A2, kw):
        attn, state = self.attn, self.state
        if (
            os.environ.get("JW_C0_ZERO_IK", "0") == "1"
            and int(state.kv_actual) == 0
            and getattr(state, "index_k", None) is not None
            and "src_state" not in kw
        ):
            _ik = state.index_k
            _z = ttnn.zeros(list(_ik.shape), dtype=_ik.dtype, layout=_ik.layout, device=self.mesh_device,
                            memory_config=_ik.memory_config())
            ttnn.copy(_z, _ik)
            ttnn.deallocate(_z)
        self._jw_a2a_probe("before prepare")
        attn.prepare_chunk(state, real_len)
        self._jw_a2a_probe("after prepare")
        self._jw_t("prepare")
        if HP.ON:
            HP.mark("attn.prepare")
        outs = A1.replay()
        self._jw_a2a_probe("after A1")
        self._jw_t("A1")
        if HP.ON:
            HP.mark("attn.A1")
        attn.glue_chunk(state, outs, real_len, None, **(dict(src_state=kw["src_state"]) if "src_state" in kw else {}))
        self._jw_a2a_probe("after glue")
        self._jw_t("glue")
        if os.environ.get("JW_C0_IDX", "0") == "1" and int(state.kv_actual) == 0 and type(attn).__name__ == "V41CSA":
            from .attention import jw_c0_idx_debug

            bk = attn.capacity_buckets(state, int(h.shape[2]))
            jw_c0_idx_debug(attn, h, outs, state, bk[0] if bk else None)
            if os.environ.get("JW_C0_A2A", "0") == "1":  # jw debug: the q all-to-all alone, on a fresh copy, then on q itself
                from loguru import logger as _jl
                qc = ttnn.clone(outs[0])
                ttnn.synchronize_device(self.mesh_device)
                _jl.warning(f"[jw c0idx] a2a test on a clone of q {tuple(qc.shape)} {qc.dtype} {qc.memory_config()} ...")
                t = ttnn.experimental.all_to_all_async_generic(qc, in_dim=1, out_dim=2, num_links=attn.ccl_num_links,
                                                               memory_config=ttnn.DRAM_MEMORY_CONFIG, cluster_axis=attn.tp_axis)
                ttnn.synchronize_device(self.mesh_device)
                _jl.warning("[jw c0idx] a2a on the clone OK")
            if os.environ.get("JW_C0_EAGER", "0") == "1":  # jw debug: the whole chunk-0 A2 eagerly on the real chunk-0 state
                from loguru import logger as _jl
                _jl.warning("[jw c0idx] eager chunk-0 forward_attn ...")
                attn._jw_os_on = True
                r = attn.forward_attn(h, outs, state, real_len, chunk0=True, kv_bucket=bk[0] if bk else None)
                _jl.warning("[jw c0idx] eager chunk-0 forward_attn returned (o_proj issued)")
                ttnn.synchronize_device(self.mesh_device)
                _jl.warning(f"[jw c0idx] eager chunk-0 forward_attn OK ({len(r)} outputs)")
            raise RuntimeError("jw c0 idx debug: stop before the chunk-0 A2 replay")
        if HP.ON:
            HP.mark("attn.glue")
        if isinstance(A2, tuple) and A2[0] == "EAGER":
            # jw JW_C0_EAGER_A2: the chunk-0 A2 eagerly, on eager-only all-to-all programs, into the A2 island's persistent
            # outputs (the consumers read the source's top-k there)
            _isl, _kw0 = A2[1], A2[2]
            if str(self.layer) in os.environ.get("JW_C0_IDXCHK", "").split(","):
                import torch as _t
                _st = _kw0.get("src_state", state)
                _m = getattr(_st, "score_mask", None)
                if _m is not None:
                    _mv = ttnn.get_device_tensors(_m)[0].cpu().to_torch().float().reshape(-1, _m.shape[-1])
                    _cap, _ch = _mv.shape[1], int(real_len)
                    _msg = []
                    for _row in (0, 1, 127, 255, 511):
                        if _row < _mv.shape[0]:
                            _f = _t.isfinite(_mv[_row])
                            _msg.append(f"r{_row}:{int(_f[:_cap - _ch].sum())}/{int(_f[_cap - _ch:].sum())}")
                    logger.warning(f"[jw maskchk] L{self.layer} mask {tuple(_m.shape)} id {id(_m)} zeroed_upto "
                                   f"{getattr(_st, 'mask_zeroed_upto', None)} entry_count {getattr(_st, 'entry_count', None)} "
                                   f"finite cache/chunk-cols {' '.join(_msg)}")
            _ld = os.environ.get("JW_C0_LOGDUMP", "")
            if _ld and _ld.split(":")[0] == str(self.layer):
                attn.indexer._jw_dump = _ld.split(":", 1)[1]
            attn._jw_eager = True
            attn._jw_os_on = os.environ.get("JW_C0_OPSYNC", "0") == "1"
            try:
                res = list(attn.forward_attn(h, outs, state, real_len, **_kw0))
            finally:
                attn._jw_eager = False
                attn._jw_os_on = False
            _chk = [int(x) for x in os.environ.get("JW_C0_IDXCHK", "").split(",") if x.strip()]
            if int(self.layer) in _chk and len(res) > 1 and res[1] is not None:
                import torch as _t
                _rate = int(attn.compressor.compress_rate)
                _devs = ttnn.get_device_tensors(res[1])
                _tp = int(attn.tp_factor)
                _S_l = int(real_len) // int(self.mesh_device.shape[0])
                for _d, _x in enumerate(_devs):
                    _i, _j = _d // _tp, _d % _tp
                    _v = _x.cpu().to_torch().to(_t.int64).reshape(-1, _x.shape[-1])
                    _rows = _v.shape[0]
                    _base = _i * _S_l + (_j * _rows if _rows * _tp == _S_l else 0)
                    _r = _t.arange(_base, _base + _rows).view(-1, 1)
                    _fin = (_v >= 0) & (_v < 1 << 30)
                    _bad = _fin & (_rate * _v + _rate - 1 > _r)
                    _sum = self.__dict__.setdefault("_jw_idxsum", [])
                    _sum.append(f"sp{_i}tp{_j}:{int(_bad.sum())}/{int(_fin.sum())}")
                    if _d == len(_devs) - 1:
                        logger.warning(f"[jw idxall] L{self.layer} future/finite per chip: {chr(32).join(_sum)}")
                        self._jw_idxsum = []
                    if _j == 0 and os.environ.get("JW_C0_IDXCHK_V", "0") == "1":
                        logger.warning(f"[jw idxchk] L{self.layer} rate {_rate} chip sp{_i}tp{_j} rows {_rows} base {_base} "
                                       f"shape {tuple(_x.shape)} {_x.dtype} finite {int(_fin.sum())} future {int(_bad.sum())} "
                                       f"max {int(_v[_fin].max()) if _fin.any() else -1} row0 {_v[0, :6].tolist()}")
            _xd = os.environ.get("JW_C0_IDXDUMP", "")
            if _xd and _xd.split(":")[0] == str(self.layer) and len(res) > 1 and res[1] is not None:
                import torch as _t
                _st = _kw0.get("src_state", state)
                _t.save(
                    dict(
                        idx=[d.cpu().to_torch() for d in ttnn.get_device_tensors(res[1])],
                        kv_bucket=_kw0.get("kv_bucket"),
                        index_k=tuple(_st.index_k.shape) if getattr(_st, "index_k", None) is not None else None,
                        score_mask=tuple(_st.score_mask.shape) if getattr(_st, "score_mask", None) is not None else None,
                        entry_count=int(getattr(_st, "entry_count", -1)),
                    ),
                    _xd.split(":", 1)[1],
                )
                logger.warning(f"[jw idxdump] L{self.layer} kv_bucket {_kw0.get('kv_bucket')} saved")
            a2 = list(_isl.outputs)
            for dst, t in zip(a2, res):
                if t is not None and dst is not None:
                    copy_into(dst, t)
                    ttnn.deallocate(t)
        else:
            a2 = A2.replay()
        self._jw_t("A2")
        self._jw_a2a_probe("after A2")
        if os.environ.get("JW_C0_NANCHK", "0") == "1" and int(state.kv_actual) == 0:
            # jw debug: the traced chunk-0 attention output (and its input h) on every chip -- non-finite count, max |x|
            import torch as _t
            for _nm, _x in (("h", h), ("y", a2[0])):
                _bad, _mx = [], 0.0
                for _d in ttnn.get_device_tensors(_x):
                    _v = _d.cpu().to_torch().float()
                    _bad.append(int((~_t.isfinite(_v)).sum()))
                    _f = _v[_t.isfinite(_v)]
                    _mx = max(_mx, float(_f.abs().max()) if _f.numel() else 0.0)
                logger.warning(f"[jw nan] L{self.layer} {_nm} {tuple(_x.shape)} nonfinite/chip {_bad} max|x| {_mx:.3g}")
        if HP.ON:
            HP.mark("attn.A2")
        attn.epilogue_chunk(state, outs, a2, None, real_len)
        self._jw_t("epilogue")
        self._jw_a2a_probe("after epilogue")
        if HP.ON:
            HP.mark("attn.epilogue")
        return a2[0]

    def _padding_rows_host(self, real_len: int, n_drop: int = 0):
        """The host twin of TtMoEGatePrefill.build_padding_config (sequential layout, right padding), same tensor spec.
        ``n_drop`` (WS9 DEC_CONE): the first ``n_drop`` SP shards count 0 real tokens (all their rows sentinel-routed).
        """
        sp, s_l = int(self.mesh_device.shape[0]), int(self.moe.gate.config.sp_dim)
        rows = [[0 if c < int(n_drop) else min(s_l, max(0, int(real_len) - c * s_l)), 0] for c in range(sp)]
        return ttnn.from_torch(
            torch.tensor(rows, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=(0, None), mesh_shape=self.mesh_device.shape),
        )

    def release_islands(self) -> None:
        for slot, (A1, A2, _kw) in (getattr(self, "_attn_islands", None) or {}).items():
            A1.release()
            A2.release()
            c0 = (getattr(self, "_a2c0", None) or {}).get(slot)
            if c0 is not None:
                c0.release()
            for _, b in (getattr(self, "_a2_buckets", None) or {}).get(slot, ()):
                b.release()
        self._attn_islands, self._a2_buckets, self._a2c0 = {}, {}, {}
        if self._islands is not None:
            self._islands[0].release()
            self._islands[1].release()
            self._islands = None
