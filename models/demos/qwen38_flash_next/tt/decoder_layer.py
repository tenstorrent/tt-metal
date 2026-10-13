# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One Qwen3.8-Flash-Next decoder layer on Blackhole Galaxy (mesh (8, 4)).

Reference: HF Qwen4ExpTextDecoderLayer. The residual is hc_count (4) streams kept concatenated as
h [1, 1, N, 4H] (4 x 2560 = 10240), carried into and out of the layer at full width:

  x, g = attn_hyper_connection.pre(h)                     -> block input [N, H], per-stream gains
  y    = GDN(x) or gated attention(x)                     (by layer_types)
  h    = attn_hyper_connection.post(h, y, g)              h_s += y * 2 g_s
  x, g = mlp_hyper_connection.pre(h)
  h    = mlp_hyper_connection.post(h, MoE(x), g)

Layout: each mesh row holds its own tokens, replicated over the row's 4 columns. The GDN / attention / MoE
blocks end in an all-reduce over the TP axis, so their outputs are full-width and replicated on the row, and the
hyper-connections run locally on every chip: the layer adds no collective of its own.

Qwen36DecoderLayer (models/demos/blackhole/qwen36/tt/layer.py) is the structural analogue; its RMSNorms are
replaced here by the hyper-connections.
"""

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen36.tt.attention.tp import TPAttention, load_attention_weights_tp
from models.demos.blackhole.qwen36.tt.gdn.tp import TPGatedDeltaNet, load_gdn_weights_tp
from models.demos.blackhole.qwen36.utils.substate import substate
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE

# GDN, and QSA attention run as full attention (see the indexer_budget check below).
SUPPORTED_LAYER_TYPES = ("linear_attention", "indexed_attention")


def _sub(sd, name):
    """Weights of sub-module name, prefix stripped; a lazy checkpoint view stays lazy."""
    return sd.sub(f"{name}.") if hasattr(sd, "sub") else substate(sd, name)


class Qwen38FlashNextDecoderLayer:
    def __init__(self, mesh, args, sd, layer_idx, tt_ccl, cache_dir=None):
        """sd: this layer's HF weights relative to the layer (linear_attn.* or self_attn.*, mlp.*,
        attn_hyper_connection.*, mlp_hyper_connection.*), e.g. args.checkpoint().layer(i).sub(f"layers.{i}.").
        cache_dir: device-weight cache directory of the layer (args.layer_cache_dir(i))."""
        if layer_idx in args.ple_layer_ids:
            raise NotImplementedError(f"layer {layer_idx} adds the per-layer n-gram embedding, not supported yet")
        self.mesh = mesh
        self.args = args
        self.layer_idx = layer_idx
        # Flash-Next names its attention layers "indexed_attention" (QSA), so Qwen36ModelArgs'
        # is_full_attention_layer ("full_attention") does not apply.
        layer_type = args.attention_type_list[layer_idx]
        if layer_type not in SUPPORTED_LAYER_TYPES:
            raise ValueError(
                f"layer {layer_idx}: unsupported layer type {layer_type!r}, expected {SUPPORTED_LAYER_TYPES}"
            )
        self.is_linear = layer_type == "linear_attention"
        # QSA keeps the top indexer_budget tokens: up to that context it is exactly full attention (TPAttention),
        # beyond it the HF layer goes sparse, which TPAttention does not implement.
        if not self.is_linear and args.max_seq_len > args.indexer_budget:
            raise NotImplementedError(
                f"layer {layer_idx}: max_seq_len {args.max_seq_len} > indexer_budget {args.indexer_budget}, "
                "sparse QSA attention is not implemented"
            )
        cache_dir = None if cache_dir is None else Path(cache_dir)

        def hc(name):
            return HyperConnection(
                mesh,
                args.dim,
                args.hc_count,
                args.hc_lowrank,
                _sub(sd, name),
                eps=args.norm_eps,
                cache_dir=None if cache_dir is None else cache_dir / name,
            )

        self.attn_hc = hc("attn_hyper_connection")
        self.mlp_hc = hc("mlp_hyper_connection")

        tp_cache = None if cache_dir is None else cache_dir / "tp"
        if self.is_linear:
            tw = load_gdn_weights_tp(mesh, _sub(sd, "linear_attn"), args, cache_dir=tp_cache)
            self.attention = TPGatedDeltaNet(mesh, args, tw, tt_ccl)
        else:
            tw = load_attention_weights_tp(mesh, _sub(sd, "self_attn"), args, cache_dir=tp_cache)
            self.attention = TPAttention(mesh, args, tw, tt_ccl)

        self.moe = Qwen38MoE(
            mesh, MoEConfig.from_args(args), _sub(sd, "mlp"), cache_dir=None if cache_dir is None else cache_dir / "mlp"
        )

    def reset_state(self):
        """New sequence: clear the GDN recurrent / conv state or the attention KV caches."""
        self.attention.reset_state()

    def _attend(self, x, mode, cos, sin, position_tensor, chunk_size, valid_len):
        if self.is_linear:
            if mode == "prefill":
                return self.attention.forward_prefill(x, chunk_size=chunk_size, valid_len=valid_len, capture_state=True)
            return self.attention.forward_decode(x)
        if mode == "prefill":
            return self.attention.forward_prefill(x, cos, sin)
        return self.attention.forward_decode(x, position_tensor, cos, sin)

    def forward(self, h, mode="decode", cos=None, sin=None, position_tensor=None, chunk_size=128, valid_len=None):
        """h [1, 1, N, 4H] (N = sequence length in prefill, users in decode) -> new residual [1, 1, N, 4H].
        cos / sin / position_tensor: rope_tp tables and decode positions (attention layers only).
        The caller keeps ownership of h."""
        assert mode in ("prefill", "decode"), mode
        # The layer carries the full four-stream residual in and out.
        residual = (1, 1, h.shape[-2], self.args.hc_count * self.args.dim)
        assert tuple(h.shape) == residual, f"layer {self.layer_idx}: residual {tuple(h.shape)}, expected {residual}"
        x, gains = self.attn_hc.forward_pre(h)
        y = self._attend(x, mode, cos, sin, position_tensor, chunk_size, valid_len)
        ttnn.deallocate(x)
        if len(y.shape) == 3:  # GDN returns [1, N, H] on some paths
            y = ttnn.reshape(y, (1, 1, y.shape[-2], y.shape[-1]))
        # The block must end full-width and replicated on the row (all-reduce, not reduce-scatter).
        expected = (1, 1, h.shape[-2], self.args.dim)
        assert tuple(y.shape) == expected, f"layer {self.layer_idx}: block output {tuple(y.shape)}, expected {expected}"
        h_attn = self.attn_hc.forward_post(h, y, gains)
        ttnn.deallocate(y)
        ttnn.deallocate(gains)

        x, gains = self.mlp_hc.forward_pre(h_attn)
        y = self.moe.forward(x)
        ttnn.deallocate(x)
        out = self.mlp_hc.forward_post(h_attn, y, gains)
        ttnn.deallocate(y)
        ttnn.deallocate(gains)
        ttnn.deallocate(h_attn)
        assert (
            tuple(out.shape) == residual
        ), f"layer {self.layer_idx}: new residual {tuple(out.shape)}, expected {residual}"
        return out
