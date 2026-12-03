# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Text decoder layer, both kinds (HF `Qwen3_5DecoderLayer`).

  h = h + mixer(input_layernorm(h))     mixer = GatedDeltaNet ("linear_attention") or GatedAttention
  h = h + mlp(post_attention_layernorm(h))

Contract
  forward(h, inputs)
  h     : [1, 1, N, hidden] TILE, residual dtype (bfloat16 by default), packed rows N = B * S_pad.
  inputs: `TextInputs` (tt/text_model.py) with the per-call device tensors: batch_size,
          cos/sin (full-attention layers), cu_window_seqlens (full-attention layers),
          gdn_token_mask (GDN layers, None unless B > 1 with padding).
  output: [1, 1, N, hidden] TILE, residual dtype. `h` is consumed (deallocated) when
          `free_input=True`.
"""

from __future__ import annotations

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.attention import GatedAttention
from models.demos.pplx_embed_v2_context.tt.chunking import map_row_blocks
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.gated_deltanet import GatedDeltaNet
from models.demos.pplx_embed_v2_context.tt.mlp import MLP
from models.demos.pplx_embed_v2_context.tt.policy import pick
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.weights import require, substate


# Per-core L1 budget (KB) of the residual stream. At 16k rows the largest static CB region ends ~1.30 MB into L1 and
# the residual (allocated top-down from 1.5 MB) must stay below it: 16k rows x 1024 bf16 is 273 KB/core on a 12x10
# worker grid but 298 KB/core on an 11x10 grid, where the stream stays in DRAM.
RESID_L1_KB = 280
# The L1 residual is used only for rows up to this padded length: longer rows run attention configs (k_chunk 256
# windowed SDPA) whose CBs clash with it.
RESID_L1_MAX_SPAD = 2048
# The residual add and the following RMSNorm run as one fused generic_op (tt/fused_norm.py) at both points of a layer;
# the precise policy uses separate ttnn ops.
FUSED_ADD_NORM = pick(True, False)


# Core-local residual (tt/fused_norm.py local_tensor): at small row counts the residual between the fused add+norm
# programs lives in each core's own L1 slice (in the row assignment of the add+norm op), so the add+norm reads h and
# writes y without crossing the NOC mesh. Only the fused add+norm chain touches it: text_model.forward turns it on per
# forward (local_begin) only when every layer takes that chain; any other consumer raises.
RESID_LOCAL = pick(True, False)
RESID_LOCAL_MAX_M = 8192
# The normed output n of the core-local add+norm (the next projection's input) goes to L1 when its per-core share fits
# the budget (the add+norm is DRAM-bound at B8 / B16: n is its only DRAM write left). Budgets (KB per core): 40 for
# the attention layers' input norm (more clashes with the attention programs' circular buffers at 16x512), 80 for the
# post-mixer norm (the SwiGLU input) and for the input norm of a GDN layer.
NORM_N_L1_KB = 40
NORM_N_L1_WIDE_KB = 80


def _n_memory_config(device, delta, out_dtype, ffn=False, gdn=False):
    kb = NORM_N_L1_WIDE_KB if ffn or gdn else NORM_N_L1_KB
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
    """Residual delta not yet added + the norm to apply (consumed by the next GDN layer's dual-matmul prologue)."""

    def __init__(self, delta, norm, x_dtype):
        self.delta, self.norm, self.x_dtype = delta, norm, x_dtype


class DecoderLayer(LightweightModule):
    def __init__(self, layer_type: str, input_norm, mixer, post_norm, mlp, precision: PrecisionConfig, layer_idx: int):
        super().__init__()
        self.layer_type = layer_type
        self.input_norm = input_norm
        input_norm._feeds_gdn = layer_type == "linear_attention"  # n-in-L1 budget by consumer (NORM_N_L1_WIDE_KB)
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
            layer.input_norm._gdn_layer = layer  # lets the previous layer defer its add+norm into this layer
        return layer

    def can_take_addnorm(self, h: ttnn.Tensor, d: ttnn.Tensor, x_dtype, inputs) -> bool:
        """This GDN layer can run the residual add + its input norm in its dual-matmul prologue."""
        if self.layer_type != "linear_attention" or not hasattr(self.mixer, "dual_spec"):
            return False
        from models.demos.pplx_embed_v2_context.tt import mm_row

        n, b = h.shape[-2], inputs.batch_size
        spec = self.mixer.dual_spec(x_dtype, b, n // b, inputs.token_chunk)
        if spec is None or n % b:
            return False
        return mm_row.use_dual_norm(h.device(), n, h.shape[-1], spec["w"].shape[-1], spec["w2"].shape[-1], x_dtype,
                                    spec["w"].dtype, True, h, d, fidelity=spec["fidelity"])

    def _gdn_addnorm(self, h: ttnn.Tensor, pend: PendingAddNorm, inputs, free_input: bool):
        """h + delta (in place into the residual when ours) and dual matmul of norm(h + delta) in one op; returns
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
            None, spec["w"], w2=spec["w2"], out_dtype=spec["out_dtype"], fidelity=spec["fidelity"],
            norm=dict(h=h, d=pend.delta, gamma=gamma, eps=pend.norm.config.eps, x_dtype=pend.x_dtype, yres=h2,
                      n_out=n, mask=inputs.gdn_token_mask),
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
            # seq_lens lets the GDN path run the causal conv over all packed rows in one call
            kw = dict(pre=pre) if pre is not None else {}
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
        """The residual stream lives in L1 (interleaved) when one copy fits in RESID_L1_KB per core and the rows are
        <= RESID_L1_MAX_SPAD long (set per call in forward). Every add / norm then reads and writes it from L1."""
        budget = RESID_L1_KB * 1024
        if not getattr(self, "_resid_l1_ok", True):
            return ttnn.DRAM_MEMORY_CONFIG
        g = h.device().compute_with_storage_grid_size()
        per_core = h.shape[-2] * h.shape[-1] * (4 if h.dtype == ttnn.float32 else 2) / (g.x * g.y)
        return ttnn.L1_MEMORY_CONFIG if per_core <= budget else ttnn.DRAM_MEMORY_CONFIG

    def residual_memory_config_for(self, rows: int, s_pad: int, device) -> ttnn.MemoryConfig:
        """residual_memory_config for a residual of `rows` rows (residual dtype, hidden width) before it exists."""
        budget = RESID_L1_KB * 1024
        if s_pad > RESID_L1_MAX_SPAD:
            return ttnn.DRAM_MEMORY_CONFIG
        g = device.compute_with_storage_grid_size()
        per_core = rows * self.mlp.config.hidden_size * (4 if self.precision.residual_dtype == ttnn.float32 else 2) / (g.x * g.y)
        return ttnn.L1_MEMORY_CONFIG if per_core <= budget else ttnn.DRAM_MEMORY_CONFIG

    def _residual_add(self, h: ttnn.Tensor, delta: ttnn.Tensor, own_h: bool) -> ttnn.Tensor:
        """h + delta in the residual dtype. When h is ours and already in L1 (see residual_memory_config) the add
        runs in place (ttnn.add_), so only one L1 copy of the stream is ever live (two copies clash with the
        larger ops' circular buffers). Returns the sum (h itself when in place)."""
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
        x = self.post_norm(h2, out_dtype=p.activation_dtype)
        f = self.mlp(x)
        ttnn.deallocate(x)
        out = self._residual_add(h2, f, own)
        ttnn.deallocate(f)
        return out

    def _fused_add_norm(self, h: ttnn.Tensor, delta: ttnn.Tensor, norm, out_dtype, own_h: bool):
        """(h + delta, norm(h + delta)) in one generic_op (RMSNorm.add_forward / tt/fused_norm.py), with
        _residual_add's placement: the sum goes in place into h when h is ours and in L1, else to
        residual_memory_config (L1 or DRAM). The normed output goes to DRAM."""
        if _LOCAL["on"] and own_h and h.dtype == delta.dtype:
            from models.demos.pplx_embed_v2_context.tt import fused_norm

            a_loc = is_local(h)
            if a_loc or fused_norm.local_tensor_bytes_per_core(h.device(), tuple(delta.padded_shape), h.dtype) <= (
                RESID_L1_KB * 1024
            ):
                y, n = norm.add_forward(h, delta, out_dtype=out_dtype, y_inplace=a_loc, a_local=a_loc, y_local=True,
                                        n_memory_config=_n_memory_config(h.device(), delta, out_dtype or h.dtype,
                                                                         ffn=norm is self.post_norm,
                                                                         gdn=getattr(norm, "_feeds_gdn", False)))
                _LOCAL["t"] = y
                return y, n
        _no_local(h, "a non-local add+norm")
        mc = self.residual_memory_config(h) if own_h else ttnn.DRAM_MEMORY_CONFIG
        inplace = (
            own_h and mc.buffer_type == ttnn.BufferType.L1 and h.memory_config().buffer_type == ttnn.BufferType.L1
        )
        return norm.add_forward(h, delta, out_dtype=out_dtype, y_inplace=inplace, y_memory_config=mc)

    def _fusable(self, h: ttnn.Tensor, delta: ttnn.Tensor, inputs) -> bool:
        p = self.precision
        hs = tuple(delta.shape) if is_local(h) else tuple(h.shape)  # a local h has its slab shape
        return (
            FUSED_ADD_NORM
            and h.dtype == p.residual_dtype
            and delta.dtype == p.residual_dtype
            and tuple(delta.shape) == hs
            and (inputs.token_chunk is None or hs[-2] <= inputs.token_chunk)
        )

    def forward(
        self, h: ttnn.Tensor, inputs, free_input: bool = False, x: ttnn.Tensor | None = None, next_norm=None,
        next_dtype=None,
    ):
        """x = this layer's input_norm(h) when the previous layer already produced it (fused add+norm);
        next_norm = the RMSNorm applied to this layer's output next (next layer's input_norm / the final norm):
        when the fused path runs, returns (out, next_norm(out) in next_dtype) instead of out."""
        p = self.precision
        self._resid_l1_ok = getattr(inputs, "s_pad", 0) <= RESID_L1_MAX_SPAD
        pre = None
        if isinstance(x, PendingAddNorm):
            _no_local(h, "the GDN dual-matmul prologue")
            # the previous layer's residual add + this layer's input norm inside the dual matmul's prologue
            h, x, pre = self._gdn_addnorm(h, x, inputs, free_input)
            free_input = True
        if x is None:
            _no_local(h, "input_norm")
            x = self.input_norm(h, out_dtype=p.activation_dtype)
        m = self.mix(x, inputs, pre=pre)
        ttnn.deallocate(x)
        if self._fusable(h, m, inputs):
            x_dt = pick(ttnn.bfloat8_b, p.activation_dtype)  # MLP input (post_attention_layernorm output)
            if not is_local(h) and self.mlp.can_addnorm(h, m, x_dt):
                # post_attention add+RMSNorm inside the SwiGLU row_matmul's prologue (no normed-x round trip,
                # no separate add+norm program); the sum goes where _fused_add_norm would put it
                mc = self.residual_memory_config(h) if free_input else ttnn.DRAM_MEMORY_CONFIG
                inplace = free_input and mc.buffer_type == h.memory_config().buffer_type
                h2 = h if inplace else ttnn.allocate_tensor_on_device(h.shape, h.dtype, ttnn.TILE_LAYOUT, h.device(), mc)
                f = self.mlp.forward_addnorm(h, m, self.post_norm, x_dt, h2)
                ttnn.deallocate(m)
                if free_input and h2 is not h:
                    ttnn.deallocate(h)
            else:
                h2, xn = self._fused_add_norm(h, m, self.post_norm, x_dt, own_h=free_input)
                ttnn.deallocate(m)
                if free_input and h2 is not h:
                    ttnn.deallocate(h)
                f = self.mlp(xn)
                ttnn.deallocate(xn)
            nxt = getattr(next_norm, "_gdn_layer", None) if next_norm is not None else None
            if (nxt is not None and not is_local(h2) and self._fusable(h2, f, inputs)
                    and nxt.can_take_addnorm(h2, f, next_dtype, inputs)):
                # hand the add + norm to the next GDN layer's dual-matmul prologue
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
