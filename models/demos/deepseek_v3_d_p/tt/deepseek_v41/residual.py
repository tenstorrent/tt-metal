# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash residual stream order and the KV-only final block."""

import ttnn
from models.demos.deepseek_v3_d_p.reference.mhc.mhc_reference import MHCConfig
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import TtMHCWrap, mhc_collapse

from .compression import HistoryProjection
from .engram_block import TtEngram
from .norm import TtLocalRmsNorm


class FlashResidual:
    """Run local residual updates around attention and the feed-forward network.

    Each sublayer consumes the previous mix and produces a new one. Engram
    updates the four streams before attention without changing the incoming mix.
    """

    def __init__(self, mesh, checkpoint, role, text_config, *, attn_norm, ffn_norm):
        if role.kv_only:
            raise ValueError("The terminal KV head does not update residuals")
        cfg = MHCConfig(
            dim=text_config["hidden_size"],
            n=text_config["hc_mult"],
            sinkhorn_iters=text_config["hc_sinkhorn_iters"],
            eps=text_config["hc_eps"],
            norm_eps=text_config["rms_norm_eps"],
        )
        prefix = f"layers.{role.layer_id}."

        def mix(step):
            names = [prefix + f"hc_{step}_{k}" for k in ("fn", "base", "scale")]
            weights = checkpoint.load(*names)
            return TtMHCWrap(mesh, cfg, *(weights[name] for name in names))

        self.attn_norm = attn_norm
        self.ffn_norm = ffn_norm
        self.attention = mix("attn")
        self.ffn = mix("ffn")
        self.engram = None
        if role.engram:
            keys = [prefix + "engram." + name for name in ("wkv.weight", "q_weight", "k_weight")]
            w = checkpoint.load(*keys)
            self.engram = TtEngram(
                mesh, wkv=w[keys[0]], q_weight=w[keys[1]], k_weight=w[keys[2]], norm_eps=cfg.norm_eps
            )

    def __call__(self, streams, pre, *, rows, attention, ffn, prepared, following):
        """Both callbacks consume normalized BF16 rows. Only FP32 streams and pre cross an Engram barrier."""
        if (rows is None) != (self.engram is None):
            raise ValueError("Supply Engram rows exactly at the two configured layers")
        if self.engram is not None:
            if prepared is not None:
                raise ValueError("Engram must update the streams before preparing attention")
            if tuple(rows.shape) != (1, 1, 160, 6144) or rows.dtype != ttnn.bfloat8_b:
                raise ValueError("Expected 160 local tokens with 24 block-float embedding rows each")
            local = ttnn.reshape(ttnn.typecast(rows, ttnn.bfloat16), (160, 6144))
            streams, pre = self.engram(local, streams, pre)

        # On entry and after Engram, the incoming pre has not yet been consumed.
        if prepared is None:
            collapsed = mhc_collapse(streams, pre, self.attention.n)
            x = self.attn_norm(ttnn.typecast(collapsed, ttnn.bfloat16))
            coefficients = self.attention.hc_mixes(streams)
        else:
            x, mixes = prepared
            coefficients = self.attention._split_sinkhorn(mixes)

        streams, x, mixes = self._advance(streams, attention(x), coefficients, self.ffn, self.ffn_norm)
        coefficients = self.ffn._split_sinkhorn(mixes)
        h = ffn(x)
        pre, post, comb = coefficients
        if following is None or following.engram is not None:
            # Terminal KV consumes pre directly. Engram must run before collapse and projection.
            streams = ttnn.experimental.deepseek_prefill.mhc_post_mix(
                streams, ttnn.typecast(h, ttnn.float32), post, comb
            )
            return streams, pre, None

        streams, x, mixes = self._advance(streams, h, coefficients, following.attention, following.attn_norm)
        return streams, pre, (x, mixes)

    @staticmethod
    def _advance(streams, h, coefficients, following, norm):
        # The current mix's pre collapses the updated streams. The following
        # projection reads those same streams to produce the next set of mixes.
        pre, post, comb = coefficients
        return ttnn.experimental.deepseek_prefill.mhc_post_norm(
            streams, h, post, comb, pre, following.fn_T, norm.weight, norm.eps
        )


class TerminalKV:
    """Collapse the final streams once and emit KV and index rows for storage."""

    def __init__(self, mesh, checkpoint, role, text_config):
        if not role.kv_only:
            raise ValueError("Expected the KV-only head")
        name = f"layers.{role.layer_id}.attn_norm.weight"
        self.n = text_config["hc_mult"]
        self.norm = TtLocalRmsNorm(
            mesh, weight=checkpoint.load(name)[name].bfloat16(), norm_eps=text_config["rms_norm_eps"]
        )
        self.projection = HistoryProjection(mesh, checkpoint, role, text_config)

    def __call__(self, streams, pre, angles, positions):
        x = self.norm(ttnn.typecast(mhc_collapse(streams, pre, self.n), ttnn.bfloat16))
        return self.projection(x, angles, positions)
