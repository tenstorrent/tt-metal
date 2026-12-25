# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Text decoder layer, both kinds (HF `Qwen3_5DecoderLayer`).

  h = h + mixer(input_layernorm(h))     mixer = GatedDeltaNet ("linear_attention") or GatedAttention
  h = h + mlp(post_attention_layernorm(h))

Contract
  forward(h, inputs)
  h     : [1, 1, N, hidden] TILE, residual dtype (float32 by default), packed rows N = B * S_pad.
  inputs: `TextInputs` (tt/text_model.py) with the per-call device tensors: batch_size,
          cos/sin (full-attention layers), cu_window_seqlens (full-attention layers),
          gdn_token_mask (GDN layers, None unless B > 1 with padding).
  output: [1, 1, N, hidden] TILE, residual dtype. `h` is consumed (deallocated) when
          `free_input=True`.
"""

from __future__ import annotations

import os

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.attention import GatedAttention
from models.demos.pplx_embed_v2_context.tt.chunking import map_row_blocks
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.gated_deltanet import GatedDeltaNet
from models.demos.pplx_embed_v2_context.tt.mlp import MLP
from models.demos.pplx_embed_v2_context.tt import mlp as _mlp_mod
from models.demos.pplx_embed_v2_context.tt import placement
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.weights import require, substate


# 280 (was 300): at 16k rows the largest static CB region ends ~1.30 MB into L1 (1301760 B; matmul CBs capped by PPLX_MM_CB_BUDGET_KB),
# so the residual (allocated top-down from 1.5 MB) must stay below ~280 KB/core. 16k rows x 1024 bf16 is 273 KB/core on a
# 12x10 grid but 298 KB/core on an 11x10 grid: with 300 every 16k-row batch crashed there;
# 280 keeps that stream in DRAM.
RESID_L1_KB = int(os.environ.get("PPLX_RESID_L1_KB", "280"))
# ... and only for rows up to this padded length: longer rows run attention configs (k_chunk 256 windowed SDPA) whose
# CBs clash with an L1 residual. Bench lengths are <= 2048.
RESID_L1_MAX_SPAD = int(os.environ.get("PPLX_RESID_L1_MAX_SPAD", "2048"))
# normed activations (input to the MLP / the token mixer) in L1 too when the residual is (experiments)
NORM_L1_FFN = os.environ.get("PPLX_NORM_L1_FFN", "0") == "1"
# GDN out projection output (residual delta) in bfp8 (lowest document cosine changes by -0.0004);
# at B16 the bfp8 delta also fits PPLX_GDN_OUT_L1_KB (74 vs 140 KB/core)
GDN_OUT_BF8 = os.environ.get("PPLX_GDN_OUT_BF8", "1") == "1"  # default ON: B8 -0.03, B16 -0.08 ms
# above it (B32: no core-local residual) the bf16 delta takes mm_row's add+norm prologue; a bfp8 one would not
GDN_OUT_BF8_MAX_ROWS = int(os.environ.get("PPLX_GDN_OUT_BF8_MAX_ROWS", "8192"))


def _bf8_delta(delta) -> bool:
    """A bfp8 mixer delta (GDN_OUT_BF8) may enter the fused add+norm (tt/fused_norm.py reads b with its own tile size
    and CB format); every other path still requires the residual dtype."""
    return GDN_OUT_BF8 and delta.dtype == ttnn.bfloat8_b


NORM_L1_MIX = os.environ.get("PPLX_NORM_L1_MIX", "0") == "1"
NORM_L1_FFN_FUSED = os.environ.get("PPLX_NORM_L1_FFN_FUSED", "0") == "1"  # fused add+norm path (MLP input bfp8)
# Residual add + the following RMSNorm fused into one generic_op (tt/fused_norm.py) at both points of a
# layer (h + mix -> post_norm, h2 + mlp -> next layer's input_norm / final norm); PPLX_FUSED_ADD_NORM=0 disables.
FUSED_ADD_NORM = os.environ.get("PPLX_FUSED_ADD_NORM", "1") == "1"
# precision: GDN input projections (names in PPLX_GDN_PROJ_HIFI2_NAMES) at HiFi2 instead of the LoFi
# projection setting in these layers (comma list / ranges; "" = none). Tiny chunks (1-2 tokens, e.g. 32 docs of ~18
# tokens) are the most precision-sensitive inputs; GDN qkv/z LoFi is what moves them (lowest cosine of a batch of 32: all LoFi
# 0.98967, below the 0.99 limit; GDN qkv+z HiFi2 in layers 0,2 0.99213, all GDN layers 0.99237, layer 0 only
# 0.99036). With "0,2": cost +0.22..0.28 ms per 16k-row call.
GDN_PROJ_HIFI2_NAMES = tuple(n for n in os.environ.get("PPLX_GDN_PROJ_HIFI2_NAMES", "qkv,z").split(",") if n)
GDN_PROJ_HIFI2_LAYERS = {
    i
    # Default "": tiny chunks run on the precise twin (tt/precise.py), so the fast path does not need it (its mean cosine
    # on long inputs 0.99615 -> 0.99591)
    for part in os.environ.get("PPLX_GDN_PROJ_HIFI2_LAYERS", "").split(",")
    if part
    for i in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])
}


# The end-of-layer residual add + the next GDN layer's input RMSNorm run in the prologue of that layer's
# DUAL qkv+z row_matmul (tt/mm_row.py, norm=...): the previous layer hands over (h, PendingAddNorm) instead of
# (h + f, norm(h + f)); 0 reverts (also mm_row.GDN_NORM / PPLX_MM_ROW_GDN_NORM).
GDN_DEFER = os.environ.get("PPLX_GDN_ADDNORM_DEFER", "1") == "1"


# CORE-LOCAL residual (tt/fused_norm.py local_tensor): at small row counts the residual between the fused
# add+norm programs lives in each core's own L1 slice (in the row assignment of the add+norm op), so the add+norm reads
# h and writes y without crossing the NOC mesh. Only the fused add+norm chain touches it: text_model.forward turns it
# on per forward (local_begin) only when every layer takes that chain; any other consumer raises. PPLX_RESID_LOCAL=0 = off.
RESID_LOCAL = os.environ.get("PPLX_RESID_LOCAL", "1") == "1"
RESID_LOCAL_MAX_M = int(os.environ.get("PPLX_RESID_LOCAL_MAX_M", "8192"))
# the normed output n of the core-local add+norm (the next projection's input) in L1 when its per-core share fits
# PPLX_NORM_N_L1_KB (the add+norm is DRAM-bound at B8 / B16 now that each core reads gamma in one request: n is its only DRAM write left).
# Bit-exact: B8 14.614 -> 14.482 ms (40 KB); 80 KB also gains at B16 (24.944 -> 24.514) BUT clashes
# in the CBs at 16x512 -> 40 KB (B8 only).
NORM_N_L1 = os.environ.get("PPLX_NORM_N_L1", "1") == "1"
NORM_N_L1_KB = int(os.environ.get("PPLX_NORM_N_L1_KB", "40"))
# the post-mixer norm (n -> the MLP's SwiGLU): 80 KB (B8 + B16) (the 16x512 clash above
# was on the input-norm side), B16 24.785 -> 24.638 ms, B8 flat.
NORM_N_L1_FFN_KB = int(os.environ.get("PPLX_NORM_N_L1_FFN_KB", "80"))
# input norm of a GDN layer (n -> GDN projections): 80 KB (B16 too),
# B16 24.421 -> 24.269 ms, B8 flat. (The attention layers' input norm stays at NORM_N_L1_KB: its 16x512 clash.)
NORM_N_L1_GDN_KB = int(os.environ.get("PPLX_NORM_N_L1_GDN_KB", "80"))


def _n_memory_config(device, delta, out_dtype, ffn=False, gdn=False):
    if not NORM_N_L1:
        return None
    kb = max(NORM_N_L1_KB, NORM_N_L1_FFN_KB) if ffn else max(NORM_N_L1_KB, NORM_N_L1_GDN_KB) if gdn else NORM_N_L1_KB
    if placement.active():
        kb = max(kb, placement.NORM_N_KB)
    g = device.compute_with_storage_grid_size()
    bpe = {ttnn.bfloat16: 2, ttnn.float32: 4}.get(out_dtype, 1.0625)
    M, W = delta.padded_shape[-2], delta.padded_shape[-1]
    return ttnn.L1_MEMORY_CONFIG if M * W * bpe / (g.x * g.y) <= kb * 1024 else None


_LOCAL = {"on": False, "t": None}


def local_begin(active: bool) -> None:
    _LOCAL["on"], _LOCAL["t"] = bool(active), None


def is_local(t) -> bool:
    return _LOCAL["t"] is not None and t is _LOCAL["t"]


def _no_local(t, where: str) -> None:
    if is_local(t):
        raise RuntimeError(f"core-local residual reached {where}")


class PendingAddNorm:
    """A residual delta not yet added + the norm to apply (consumed by the next GDN layer's DUAL prologue)."""

    def __init__(self, delta, norm, x_dtype):
        self.delta, self.norm, self.x_dtype = delta, norm, x_dtype


class DecoderLayer(LightweightModule):
    def __init__(self, layer_type: str, input_norm, mixer, post_norm, mlp, precision: PrecisionConfig, layer_idx: int):
        super().__init__()
        self.layer_type = layer_type
        self.input_norm = input_norm
        input_norm._feeds_gdn = layer_type == "linear_attention"  # n-in-L1 budget by consumer (NORM_N_L1_GDN_KB)
        self.mixer = mixer
        self.post_norm = post_norm
        self.mlp = mlp
        self.precision = precision
        self.layer_idx = layer_idx

    @classmethod
    def from_state_dict(
        cls,
        layer_state: dict[str, torch.Tensor],
        cfg: TextConfig,
        layer_idx: int,
        device,
        precision: PrecisionConfig,
        cache_dir=None,
    ) -> "DecoderLayer":
        """layer_state: the `layers.{layer_idx}.` substate of the text state dict."""
        prefix = f"layers.{layer_idx}."
        layer_type = cfg.layer_types[layer_idx]
        if layer_type == "linear_attention":
            mixer = GatedDeltaNet.from_state_dict(
                substate(layer_state, "linear_attn"), cfg, device, precision, cache_dir, prefix + "linear_attn."
            )
            if layer_idx in GDN_PROJ_HIFI2_LAYERS:
                mixer.proj_hifi2 = GDN_PROJ_HIFI2_NAMES
        else:
            mixer = GatedAttention.from_state_dict(
                substate(layer_state, "self_attn"), cfg, device, precision, cache_dir, prefix + "self_attn."
            )

        def norm(name):
            return RMSNorm.from_weight(
                require(layer_state, f"{name}.weight", prefix),
                eps=cfg.rms_norm_eps,
                zero_centered=True,
                device=device,
                precision=precision,
                cache_dir=cache_dir,
                name=prefix + name,
            )

        mlp = MLP.from_state_dict(substate(layer_state, "mlp"), cfg, device, precision, cache_dir, prefix + "mlp.")
        layer = cls(
            layer_type, norm("input_layernorm"), mixer, norm("post_attention_layernorm"), mlp, precision, layer_idx
        )
        if layer_type == "linear_attention":
            layer.input_norm._gdn_layer = layer  # lets the previous layer defer its add+norm
        return layer

    def can_take_addnorm(self, h: ttnn.Tensor, d: ttnn.Tensor, x_dtype, inputs) -> bool:
        """This GDN layer can run the residual add + its input norm in its DUAL prologue."""
        if not GDN_DEFER or self.layer_type != "linear_attention" or not hasattr(self.mixer, "dual_spec"):
            return False
        from models.demos.pplx_embed_v2_context.tt import mm_row

        n, b = h.shape[-2], inputs.batch_size
        spec = self.mixer.dual_spec(x_dtype, b, n // b, inputs.token_chunk)
        if spec is None or n % b:
            return False
        return mm_row.use_dual_norm(
            h.device(),
            n,
            h.shape[-1],
            spec["w"].shape[-1],
            spec["w2"].shape[-1],
            x_dtype,
            spec["w"].dtype,
            True,
            h,
            d,
            fidelity=spec["fidelity"],
        )

    def _gdn_addnorm(self, h: ttnn.Tensor, pend: PendingAddNorm, inputs, free_input: bool):
        """h + delta (in place into the residual when ours) and DUAL(norm(h + delta)) in one op; returns
        (h2, n, (qkv, z)); n (normed, pad-masked, x_dtype) feeds the gates kernel."""
        from models.demos.pplx_embed_v2_context.tt import mm_row

        n_rows, b = h.shape[-2], inputs.batch_size
        spec = self.mixer.dual_spec(pend.x_dtype, b, n_rows // b, inputs.token_chunk)
        mc = self.residual_memory_config(h) if free_input else ttnn.DRAM_MEMORY_CONFIG
        inplace = free_input and mc.buffer_type == h.memory_config().buffer_type
        h2 = h if inplace else ttnn.allocate_tensor_on_device(h.shape, h.dtype, ttnn.TILE_LAYOUT, h.device(), mc)
        n = ttnn.allocate_tensor_on_device(h.shape, pend.x_dtype, ttnn.TILE_LAYOUT, h.device(), ttnn.DRAM_MEMORY_CONFIG)
        gamma = pend.norm.gamma_for_prologue(mm_row.NORM_GAMMA_DTYPE)
        qkv, z = mm_row.row_matmul(
            None,
            spec["w"],
            w2=spec["w2"],
            out_dtype=spec["out_dtype"],
            fidelity=spec["fidelity"],
            norm=dict(
                h=h,
                d=pend.delta,
                gamma=gamma,
                eps=pend.norm.config.eps,
                x_dtype=pend.x_dtype,
                yres=h2,
                n_out=n,
                mask=inputs.gdn_token_mask,
                gamma_rows=pend.norm.gamma_rows_for_prologue() if mm_row.NORM_GAMMA_ROWS else None,
            ),
        )
        ttnn.deallocate(pend.delta)
        if free_input and h2 is not h:
            ttnn.deallocate(h)
        return h2, n, (qkv, z)

    def load_device_weights(self) -> None:
        self.input_norm.load_device_weights()
        self.mixer.load_device_weights()
        self.post_norm.load_device_weights()
        self.mlp.load_device_weights()

    def mix(self, x: ttnn.Tensor, inputs, pre=None) -> ttnn.Tensor:
        """Token mixer on the normed input x (bfloat16) -> residual dtype."""
        if self.layer_type == "linear_attention":
            # gdn: seq_lens lets the GDN v2 path run the causal conv over all packed rows in one call
            kw = dict(pre=pre) if pre is not None else {}
            if (
                GDN_OUT_BF8
                and self.precision.residual_dtype == ttnn.bfloat16
                and not _mlp_mod.DOWN_HP[0]
                and x.shape[-2] <= GDN_OUT_BF8_MAX_ROWS
            ):
                # long-span batches only (span-keyed like the HP down projection; the precise twin keeps its dtypes)
                kw["out_dtype"] = ttnn.bfloat8_b
            return self.mixer(
                x,
                inputs.batch_size,
                token_mask=inputs.gdn_token_mask,
                token_chunk=inputs.token_chunk,
                seq_lens=inputs.seq_lens,
                **kw,
            )
        return self.mixer(x, inputs.cos, inputs.sin, inputs.cu_window_seqlens, inputs=inputs)

    def residual_memory_config(self, h: ttnn.Tensor) -> ttnn.MemoryConfig:
        """The residual stream lives in L1 (interleaved) when one copy fits in PPLX_RESID_L1_KB per core
        (default 280 KB; 0 = always DRAM) and the rows are <= RESID_L1_MAX_SPAD long (set per call in forward).
        Every add / norm then reads and writes it from L1 instead of DRAM."""
        budget = RESID_L1_KB * 1024
        if budget <= 0 or not getattr(self, "_resid_l1_ok", True):
            return ttnn.DRAM_MEMORY_CONFIG
        g = h.device().compute_with_storage_grid_size()
        per_core = h.shape[-2] * h.shape[-1] * (4 if h.dtype == ttnn.float32 else 2) / (g.x * g.y)
        return ttnn.L1_MEMORY_CONFIG if per_core <= budget else ttnn.DRAM_MEMORY_CONFIG

    def residual_memory_config_for(self, rows: int, s_pad: int, device) -> ttnn.MemoryConfig:
        """residual_memory_config for a residual of `rows` rows (residual dtype, hidden width) before it exists."""
        budget = RESID_L1_KB * 1024
        if budget <= 0 or s_pad > RESID_L1_MAX_SPAD:
            return ttnn.DRAM_MEMORY_CONFIG
        g = device.compute_with_storage_grid_size()
        per_core = (
            rows
            * self.mlp.config.hidden_size
            * (4 if self.precision.residual_dtype == ttnn.float32 else 2)
            / (g.x * g.y)
        )
        return ttnn.L1_MEMORY_CONFIG if per_core <= budget else ttnn.DRAM_MEMORY_CONFIG

    def _residual_add(self, h: ttnn.Tensor, delta: ttnn.Tensor, own_h: bool) -> ttnn.Tensor:
        """h + delta in the residual dtype. When h is ours and already in L1 (see residual_memory_config) the add
        runs in place (ttnn.add_), so only one L1 copy of the stream is ever live. Returns the sum (h itself when in place).
        """
        p = self.precision
        _no_local(h, "_residual_add")
        # Only an owned stream may move to / stay in L1: a non-owned add (the per-row-block FFN of the token_chunk
        # path, whose blocks are then concatenated) would leave several L1 copies live.
        mc = self.residual_memory_config(h) if own_h else ttnn.DRAM_MEMORY_CONFIG
        if (
            own_h
            and mc.buffer_type == ttnn.BufferType.L1
            and h.memory_config().buffer_type == ttnn.BufferType.L1
            and h.dtype == p.residual_dtype
            and delta.dtype == h.dtype
            and tuple(delta.shape) == tuple(h.shape)
        ):
            ttnn.add_(h, delta)
            return h
        return ttnn.add(h, delta, memory_config=mc, dtype=p.residual_dtype)

    def _ffn_block(self, h2: ttnn.Tensor, own: bool = False) -> ttnn.Tensor:
        """h2 + mlp(post_norm(h2)) on a block of rows (token-wise); in place into h2 when own (see _residual_add)."""
        p = self.precision
        _no_local(h2, "_ffn_block")
        x_mc = self.residual_memory_config(h2) if NORM_L1_FFN else None
        x = self.post_norm(h2, out_dtype=p.activation_dtype, memory_config=x_mc)
        f = self.mlp(x)
        ttnn.deallocate(x)
        out = self._residual_add(h2, f, own)
        ttnn.deallocate(f)
        return out

    def _fused_add_norm(self, h: ttnn.Tensor, delta: ttnn.Tensor, norm, out_dtype, own_h: bool, n_l1: bool = False):
        """(h + delta, norm(h + delta)) in one generic_op (RMSNorm.add_forward / tt/fused_norm.py), with
        _residual_add's placement: the sum goes in place into h when h is ours and in L1, else to
        residual_memory_config (L1 or DRAM). The normed output goes to DRAM."""
        if _LOCAL["on"] and own_h and (h.dtype == delta.dtype or _bf8_delta(delta)):
            from models.demos.pplx_embed_v2_context.tt import fused_norm

            a_loc = is_local(h)
            if a_loc or fused_norm.local_tensor_bytes_per_core(h.device(), tuple(delta.padded_shape), h.dtype) <= (
                RESID_L1_KB * 1024
            ):
                y, n = norm.add_forward(
                    h,
                    delta,
                    out_dtype=out_dtype,
                    y_inplace=a_loc,
                    a_local=a_loc,
                    y_local=True,
                    n_memory_config=_n_memory_config(
                        h.device(),
                        delta,
                        out_dtype or h.dtype,
                        ffn=norm is self.post_norm,
                        gdn=getattr(norm, "_feeds_gdn", False),
                    ),
                )
                _LOCAL["t"] = y
                return y, n
        _no_local(h, "a non-local add+norm")
        mc = self.residual_memory_config(h) if own_h else ttnn.DRAM_MEMORY_CONFIG
        inplace = own_h and mc.buffer_type == ttnn.BufferType.L1 and h.memory_config().buffer_type == ttnn.BufferType.L1
        # n_l1 (PPLX_NORM_L1_FFN_FUSED): the normed output (the MLP input) in L1 next to the L1 residual
        n_mc = ttnn.L1_MEMORY_CONFIG if n_l1 and inplace else None
        return norm.add_forward(
            h, delta, out_dtype=out_dtype, y_inplace=inplace, y_memory_config=mc, n_memory_config=n_mc
        )

    def _fusable(self, h: ttnn.Tensor, delta: ttnn.Tensor, inputs) -> bool:
        p = self.precision
        hs = tuple(delta.shape) if is_local(h) else tuple(h.shape)  # a local h has its slab shape
        return (
            FUSED_ADD_NORM
            and h.dtype == p.residual_dtype
            and (delta.dtype == p.residual_dtype or _bf8_delta(delta))
            and tuple(delta.shape) == hs
            and (inputs.token_chunk is None or hs[-2] <= inputs.token_chunk)
        )

    def forward(
        self,
        h: ttnn.Tensor,
        inputs,
        free_input: bool = False,
        x: ttnn.Tensor | None = None,
        next_norm=None,
        next_dtype=None,
    ):
        """x = this layer's input_norm(h) when the previous layer already produced it (fused add+norm);
        next_norm = the RMSNorm applied to this layer's output next (next layer's input_norm / the final norm):
        when the fused path runs, returns (out, next_norm(out) in next_dtype) instead of out."""
        p = self.precision
        self._resid_l1_ok = getattr(inputs, "s_pad", 0) <= RESID_L1_MAX_SPAD
        pre = None
        if isinstance(x, PendingAddNorm):
            _no_local(h, "the GDN DUAL prologue")
            # the previous layer's residual add + this layer's input norm inside DUAL's prologue
            h, x, pre = self._gdn_addnorm(h, x, inputs, free_input)
            free_input = True
        if x is None:
            _no_local(h, "input_norm")
            x_mc = self.residual_memory_config(h) if NORM_L1_MIX else None
            x = self.input_norm(h, out_dtype=p.activation_dtype, memory_config=x_mc)
        m = self.mix(x, inputs, pre=pre)
        ttnn.deallocate(x)
        if self._fusable(h, m, inputs):
            # MLP input (post_attention_layernorm output) in bfp8 by default; env PPLX_MLP_X_DTYPE=bf16 reverts
            x_dt = (
                ttnn.bfloat8_b if os.environ.get("PPLX_MLP_X_DTYPE", "bf8") == "bf8" else p.activation_dtype
            )  # bf8: +1.3 % faster
            if not is_local(h) and m.dtype == h.dtype and self.mlp.can_addnorm(h, m, x_dt):
                # post_attention add+RMSNorm inside the SwiGLU row_matmul's prologue (no normed-x round
                # trip, no separate add+norm program); the sum goes where _fused_add_norm would put it
                mc = self.residual_memory_config(h) if free_input else ttnn.DRAM_MEMORY_CONFIG
                inplace = free_input and mc.buffer_type == h.memory_config().buffer_type
                h2 = (
                    h if inplace else ttnn.allocate_tensor_on_device(h.shape, h.dtype, ttnn.TILE_LAYOUT, h.device(), mc)
                )
                f = self.mlp.forward_addnorm(h, m, self.post_norm, x_dt, h2)
                ttnn.deallocate(m)
                if free_input and h2 is not h:
                    ttnn.deallocate(h)
            else:
                h2, xn = self._fused_add_norm(h, m, self.post_norm, x_dt, own_h=free_input, n_l1=NORM_L1_FFN_FUSED)
                ttnn.deallocate(m)
                if free_input and h2 is not h:
                    ttnn.deallocate(h)
                f = self.mlp(xn)
                ttnn.deallocate(xn)
            nxt = getattr(next_norm, "_gdn_layer", None) if next_norm is not None else None
            if (
                nxt is not None
                and not is_local(h2)
                and self._fusable(h2, f, inputs)
                and nxt.can_take_addnorm(h2, f, next_dtype, inputs)
            ):
                # hand the add + norm to the next GDN layer's DUAL prologue
                return (h2, PendingAddNorm(f, next_norm, next_dtype))
            if next_norm is not None and self._fusable(h2, f, inputs):
                out, xn_next = self._fused_add_norm(h2, f, next_norm, next_dtype, own_h=True)
                ret = (out, xn_next)
            else:
                out = self._residual_add(h2, f, own_h=True)
                ret = out
            ttnn.deallocate(f)
            if out is not h2:
                ttnn.deallocate(h2)
            return ret
        h2 = self._residual_add(h, m, own_h=free_input)
        ttnn.deallocate(m)
        if free_input and h2 is not h:
            ttnn.deallocate(h)
        if inputs.token_chunk is None or h2.shape[-2] <= inputs.token_chunk:
            out = self._ffn_block(h2, own=True)
        else:
            out = map_row_blocks(self._ffn_block, h2, inputs.token_chunk)
        if out is not h2:
            ttnn.deallocate(h2)
        return out
