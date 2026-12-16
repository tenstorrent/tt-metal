# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 Gated DeltaNet linear attention (HF ``Qwen3_5GatedDeltaNet``), training path (no recurrent-state cache).

in_proj_qkv -> causal depthwise conv + SiLU (``ttml.ops.conv.qkv_causal_conv1d_silu``) -> L2-normalised q, k
(``ttml.ops.rmsnorm.rmsnorm`` per head with gamma 1/sqrt(K) and eps/K, which is x / sqrt(sum(x^2) + eps)) ->
``ttml.ops.chunk_gated_delta_rule`` with gate g = -exp(A_log) * softplus(a + dt_bias) and beta = sigmoid(b) ->
per-head gated RMSNorm with z (``ttml.ops.rmsnorm.gated_rmsnorm``) -> out_proj. b and a come from one projection,
``in_proj_ba`` = [HF in_proj_b | HF in_proj_a].
"""

from __future__ import annotations

import ttml
import ttnn
from ttml.modules import AbstractModuleBase, LinearLayer, Parameter

from .autograd_ops import deltanet_decay, sigmoid_fp32

_INIT = ttml.init.normal(0.0, 0.02)


def _linear(n_in: int, n_out: int) -> LinearLayer:
    return LinearLayer(n_in, n_out, False, weight_init=_INIT)


class Qwen3_5GatedDeltaNet(AbstractModuleBase):
    """Gated DeltaNet linear attention (HF Qwen3_5GatedDeltaNet), training path only (no cache)."""

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.eps = config.rms_norm_eps
        if config.linear_conv_kernel_dim != 4:
            raise ValueError("ttml's qkv_causal_conv1d_silu supports a 4-tap kernel only")
        conv_dim = 2 * self.key_dim + self.value_dim
        h = config.hidden_size

        self.in_proj_qkv = _linear(h, conv_dim)
        self.in_proj_z = _linear(h, self.value_dim)
        self.in_proj_ba = _linear(h, 2 * self.num_v_heads)  # [b | a]: one read of the hidden state for both
        self.out_proj = _linear(self.value_dim, h)
        # Depthwise conv taps: tap_j multiplies x[t - 3 + j] (= HF conv1d.weight[:, 0, j]).
        self.conv_tap0 = Parameter(ttml.init.zeros()((1, 1, 1, conv_dim)))
        self.conv_tap1 = Parameter(ttml.init.zeros()((1, 1, 1, conv_dim)))
        self.conv_tap2 = Parameter(ttml.init.zeros()((1, 1, 1, conv_dim)))
        self.conv_tap3 = Parameter(ttml.init.ones()((1, 1, 1, conv_dim)))
        self.A_log = Parameter(ttml.init.zeros()((1, 1, 1, self.num_v_heads)))
        self.dt_bias = Parameter(ttml.init.ones()((1, 1, 1, self.num_v_heads)))
        # Per-head gated RMSNorm over head_v_dim (plain weight, not zero-centered).
        self.norm_weight = Parameter(ttml.init.ones()((1, 1, 1, self.head_v_dim)))
        self._history = None
        self._l2_gamma = None

    def _zero_history(self, like):
        if self._history is None:
            conv_dim = 2 * self.key_dim + self.value_dim
            self._history = ttnn.zeros(
                [1, 1, 3, conv_dim], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=like.get_value().device()
            )
        return self._history

    def _l2norm_heads(self, x, num_heads, eps: float = 1e-6):
        """x / sqrt(sum(x^2) + eps) per head (HF/FLA l2norm), as an RMSNorm over [B, 1, T * heads, K] rows."""
        b, _, t, _ = x.shape()
        k = self.head_k_dim
        value = x.get_value()
        if self._l2_gamma is None or self._l2_gamma.get_value().dtype != value.dtype:
            gamma = ttnn.full(
                [1, 1, 1, k], k**-0.5, dtype=value.dtype, layout=ttnn.TILE_LAYOUT, device=value.device()
            )
            self._l2_gamma = ttml.autograd.create_tensor(gamma, requires_grad=False)
        x = ttml.ops.reshape.reshape(x, [b, 1, t * num_heads, k])
        x = ttml.ops.rmsnorm.rmsnorm(x, self._l2_gamma, eps / k)
        return ttml.ops.reshape.reshape(x, [b, 1, t, num_heads * k])

    def forward(
        self,
        hidden_states,
        mask=None,
        past_key_values=None,
        position_offset=0,
        rope_positions=None,
        deltanet_reset=None,
        conv_keep=None,
    ):
        """``deltanet_reset`` / ``conv_keep``: packed-sequence isolation (see ``packing``), None otherwise.

        deltanet_reset: [B, 1, T, 1] fp32 offsets added to the decay gate (RESET at each packed example's first token
        resets the recurrent state); conv_keep: [B, 1, T, 1], 0 at filler tokens so each example's conv starts from
        zeros.
        """
        if past_key_values is not None:
            raise NotImplementedError("Qwen3_5GatedDeltaNet has no KV/state cache yet (training only)")
        if hidden_states.shape()[0] != 1:
            raise ValueError("qkv_causal_conv1d_silu takes one sequence per device; use micro-batch 1")

        qkv = self.in_proj_qkv(hidden_states)
        if conv_keep is not None:
            qkv = ttml.ops.binary.mul(qkv, conv_keep)
        z = self.in_proj_z(hidden_states)
        ba = self.in_proj_ba(hidden_states)
        hv = self.num_v_heads
        b = ttml.ops.reshape.slice(ba, 3, 0, hv)
        a = ttml.ops.reshape.slice(ba, 3, hv, 2 * hv)

        q, k, v = ttml.ops.conv.qkv_causal_conv1d_silu(
            qkv,
            self._zero_history(hidden_states),
            self.conv_tap0.tensor,
            self.conv_tap1.tensor,
            self.conv_tap2.tensor,
            self.conv_tap3.tensor,
            self.key_dim,
            self.key_dim,
            self.value_dim,
        )
        q = self._l2norm_heads(q, self.num_k_heads)
        k = self._l2norm_heads(k, self.num_k_heads)
        beta = sigmoid_fp32(b)
        reset = None if deltanet_reset is None else deltanet_reset.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        g = deltanet_decay(a, self.A_log.tensor, self.dt_bias.tensor, reset)

        # Head-major output [B*HV, 1, T, V]; the op repeats each k head HV/HK times (HF repeat_interleave).
        core = ttml.ops.chunk_gated_delta_rule.chunk_gated_delta_rule(
            q, k, v, g, beta, self.head_k_dim, 64, self.head_k_dim**-0.5
        )
        core = ttml.ops.rmsnorm.gated_rmsnorm(core, z, self.norm_weight.tensor, self.eps)
        return self.out_proj(core)
