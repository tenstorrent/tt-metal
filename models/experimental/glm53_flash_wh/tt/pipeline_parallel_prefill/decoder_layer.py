# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.3-Flash decoder layer on a TP stage (modeling_glm5_next.py:1278-1348).

    streams (bf16 RM [1, 1, T, hc * D], HF's [B, S, hc, D] memory order)
      -> attn_hc.pre -> input_layernorm -> KDA | MLA -> attn_hc.post  -> bf16 RM streams
      -> ffn_hc.pre  -> post_attention_layernorm -> MLP | MoE -> ffn_hc.post -> bf16 RM streams

The residual streams are rounded to bf16 at each sublayer boundary exactly where HF rounds them (it carries them in
the model dtype); the mHC projection / Sinkhorn / collapse / mix run in fp32 TILE inside the sublayer.
"""

from __future__ import annotations

import ttnn
from models.experimental.glm53_flash_wh.tt.hyperconnection import HyperConnection

from .common import (
    RM,
    TILE,
    ChunkInfo,
    DecodeInfo,
    TPContext,
    WeightLoader,
    decode_rms_norm,
    norm_gamma_rm,
    sparse_from,
    to_rm,
    to_tile,
)
from .decode_mhc import DecodeHyperConnection, DecodeHyperConnectionN, fn_blocks
from .ffn import MoEEP, SwiGLUTP
from .kda import KDA_FUSED_DECODE, KDAFusedCache, KDAFusedSpecCache, KDAPrefill
from .mla import MLAPrefill, MLAState
from .prefill_mhc import PACKED_MHC, PackedHyperConnection, fn_packed, pack_streams, unpack_streams


class DecoderLayer:
    def __init__(self, ctx: TPContext, cfg, layer_idx: int, src, cache_dir=None):
        self.ctx = ctx
        self.idx = layer_idx
        self.eps = cfg.rms_norm_eps
        self.cfg_sparse_from = sparse_from(cfg)
        self.is_kda = cfg.layer_types[layer_idx] == "linear_attention"
        self.is_moe = cfg.mlp_layer_types[layer_idx] == "sparse"
        load = WeightLoader(ctx, cache_dir, f"L{layer_idx}")

        def hc(name):
            fn_t = load(f"hc_{name}.fn_t", lambda: src[f"hc_{name}_fn"].t())
            return HyperConnection(
                ctx.device,
                fn_t,
                src[f"hc_{name}_base"].float(),
                src[f"hc_{name}_scale"].float(),
                hc_mult=cfg.hc_mult,
                hidden_size=cfg.hidden_size,
                sinkhorn_iters=cfg.hc_sinkhorn_iters,
                hc_eps=cfg.hc_eps,
                norm_eps=cfg.rms_norm_eps,
            )

        self.attn_hc = hc("attn")
        self.ffn_hc = hc("ffn")

        def hc_packed(name, hcon):  # the token-packed prefill form (prefill_mhc.py), same constants
            fn_p = load(
                f"hc_{name}.fn_p",
                lambda: fn_packed(src[f"hc_{name}_fn"], cfg.hc_mult, cfg.hidden_size),
                dtype=ttnn.bfloat16,
            )
            return PackedHyperConnection(ctx, hcon, fn_p, cfg.hc_mult, cfg.hidden_size)

        self.attn_hc_p = hc_packed("attn", self.attn_hc)
        self.ffn_hc_p = hc_packed("ffn", self.ffn_hc)

        def hc_dec(name, hcon):  # the packed-stream decode form, same constants (fn is bf16 in the checkpoint)
            fn_dec = load(
                f"hc_{name}.fn_dec16",
                lambda: fn_blocks(src[f"hc_{name}_fn"], cfg.hc_mult, cfg.hidden_size)[None, None],
                dtype=ttnn.bfloat16,
            )
            return DecodeHyperConnection(ctx, hcon, fn_dec, cfg.hc_mult, cfg.hidden_size)

        self.attn_hc_dec = hc_dec("attn", self.attn_hc)
        self.ffn_hc_dec = hc_dec("ffn", self.ffn_hc)
        gamma = lambda k: (lambda: src[k].float().reshape(1, 1, 1, -1))
        self.attn_norm = load("input_layernorm", gamma("input_layernorm.weight"))
        self.ffn_norm = load("post_attention_layernorm", gamma("post_attention_layernorm.weight"))
        gamma_rm = lambda k: load(f"{k}.rm", lambda: norm_gamma_rm(src[f"{k}.weight"]), dtype=ttnn.bfloat16, layout=RM)
        self.attn_norm_rm = gamma_rm("input_layernorm")
        self.ffn_norm_rm = gamma_rm("post_attention_layernorm")
        self.attn = KDAPrefill(ctx, cfg, src, load) if self.is_kda else MLAPrefill(ctx, cfg, src, load)
        if self.is_moe:
            self.mlp = MoEEP(ctx, cfg, src, load)
        else:
            self.mlp = SwiGLUTP(ctx, src, "mlp", load, cfg.swiglu_limit, "mlp")

    def new_state(self):
        return self.attn.new_state() if self.is_kda else MLAState()

    def _sublayer(self, streams_rm, hcon, norm, body):
        x = to_tile(streams_rm, ttnn.float32)
        h, post, comb = hcon.pre(x)
        h = ttnn.typecast(h, ttnn.bfloat16)
        h = ttnn.rms_norm(h, weight=norm, epsilon=self.eps, compute_kernel_config=self.ctx.hifi4)
        y = body(h)
        out = hcon.post(y, x, post, comb)
        ttnn.deallocate(x)
        return to_rm(out, ttnn.bfloat16)

    def _sublayer_packed(self, xp, hcon, norm, body):
        h, post, comb = hcon.pre(xp)
        h = ttnn.rms_norm(h, weight=norm, epsilon=self.eps, compute_kernel_config=self.ctx.hifi4)
        y = body(h)
        return hcon.post(y, xp, post, comb)

    def _bodies(self, state, info: ChunkInfo):
        new_state = [None]

        def attn(h):
            if self.is_kda:
                y, new_state[0] = self.attn.forward(h, state, info.n_valid, info.valid())
            else:
                y, new_state[0] = self.attn.forward(h, state, info)
            return y

        if info.n_valid == 1 and info.t == TILE:
            # a one-token chunk (an eager decode step): the decode FFN, as the traced graph runs it (row 0)
            ffn = lambda h: self.mlp.decode_forward(h, info.valid())
        else:
            ffn = lambda h: self.mlp.forward(h, info.valid())
        return attn, ffn, new_state

    def forward_packed(self, xp: ttnn.Tensor, state, info: ChunkInfo):
        """Token-packed streams (``prefill_mhc.py``): bf16 TILE [1, 1, hc T, D] -> (same, new state)."""
        attn, ffn, new_state = self._bodies(state, info)
        s = self._sublayer_packed(xp, self.attn_hc_p, self.attn_norm, attn)
        out = self._sublayer_packed(s, self.ffn_hc_p, self.ffn_norm, ffn)
        ttnn.deallocate(s)
        return out, new_state[0]

    def forward(self, streams_rm: ttnn.Tensor, state, info: ChunkInfo):
        """streams_rm bf16 RM [1, 1, T, hc * D] -> (bf16 RM [1, 1, T, hc * D], new state)."""
        n = self.attn_hc.n
        if PACKED_MHC:
            xp = pack_streams(self.ctx, streams_rm, n)
            out, st = self.forward_packed(xp, state, info)
            ttnn.deallocate(xp)
            return unpack_streams(self.ctx, out, n), st
        attn, ffn, new_state = self._bodies(state, info)
        s = self._sublayer(streams_rm, self.attn_hc, self.attn_norm, attn)
        s = self._sublayer(s, self.ffn_hc, self.ffn_norm, ffn)
        return s, new_state[0]

    # ---------------------------------------------------------------------------------------------------------
    def decode_cache(self, state, max_seq: int):
        """This layer's persistent traced-decode carry, seeded from a (prefilled) sequence state."""
        if self.is_kda:
            st = state if state is not None else self.attn.new_state()
            return self.attn.decode_cache_fused(st) if KDA_FUSED_DECODE else self.attn.decode_cache(st)
        return self.attn.decode_cache(state if state is not None else MLAState(), max_seq)

    def enter_sparse(self, cache) -> None:
        """Before the first sparse-form decode step (``DecodeInfo.sparse``): seed the DSA pooled-key cache."""
        if not self.is_kda:
            self.attn.seed_pooled(cache)

    def _decode_sublayer(self, packed, hcon, norm, body):
        """One sublayer of a decode step on packed streams (see ``decode_mhc.py``)."""
        h, bc, bp = hcon.pre(packed)  # bf16 streams straight into the fp32-accumulating matmuls
        h = decode_rms_norm(self.ctx, h, norm, self.eps)
        y = body(h)
        return hcon.post(y, packed, bc, bp)

    def decode_step(self, packed: ttnn.Tensor, cache, info: DecodeInfo) -> ttnn.Tensor:
        """One traced decode step on packed streams (bf16 TILE [1, 1, 32, D], rows 0 .. hc - 1 the token's streams,
        see ``decode_mhc.py``): the sublayer bodies see a 32-row chunk with row 0 real, the carry is updated in place
        (persistent buffers) and nothing depends on host values."""

        def attn(h):
            if not self.is_kda:
                return self.attn.decode_traced(h, cache, info)
            if isinstance(cache, KDAFusedCache):
                return self.attn.decode_step_fused(h, cache)
            return self.attn.decode_step(h, cache)

        s = self._decode_sublayer(packed, self.attn_hc_dec, self.attn_norm_rm, attn)
        return self._decode_sublayer(
            s, self.ffn_hc_dec, self.ffn_norm_rm, lambda h: self.mlp.decode_forward(h, info.valid())
        )

    # ---------------------------------------------------------------------------------------------------------
    # speculative verify (``spec_decode.py``): n tokens a step, rows 0 .. n - 1
    def spec_cache(self, state, max_seq: int, n: int):
        """This layer's verify-step carry (KDA: candidate states; MLA: the decode caches), seeded from ``state``."""
        if not hasattr(self, "attn_hc_v"):
            mk = lambda d: DecodeHyperConnectionN(self.ctx, d.hcon, d.fn_dec, d.n, d.hidden, n)
            self.attn_hc_v, self.ffn_hc_v = mk(self.attn_hc_dec), mk(self.ffn_hc_dec)
        if self.is_kda:
            st = state if state is not None else self.attn.new_state()
            return self.attn.spec_cache_fused(st, n) if KDA_FUSED_DECODE else self.attn.spec_cache(st)
        return self.attn.spec_cache(state if state is not None else MLAState(), max_seq, n)

    def verify_step(self, packed: ttnn.Tensor, cache, info) -> ttnn.Tensor:
        """One verify step on packed streams (token t in rows hc t ..; see ``DecodeHyperConnectionN``)."""
        if isinstance(cache, KDAFusedSpecCache):
            attn = lambda h: self.attn.decode_verify_fused(h, cache, info)
        else:
            attn = lambda h: self.attn.decode_verify(h, cache, info)
        s = self._decode_sublayer(packed, self.attn_hc_v, self.attn_norm_rm, attn)
        return self._decode_sublayer(s, self.ffn_hc_v, self.ffn_norm_rm, lambda h: self.mlp.decode_verify(h, info.n))
