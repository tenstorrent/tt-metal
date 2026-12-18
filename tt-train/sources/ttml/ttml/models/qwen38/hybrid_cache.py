# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hybrid KV + recurrent state cache for Qwen3.8 autoregressive generation.

Qwen3.8-27B alternates 3 Gated DeltaNet (linear attention) layers and 1 Gated
Attention (full attention) layer per 4-layer block (48 DeltaNet + 16 attention):

  * **Full-attention layers** store growing ``(K, V)`` tensors ``[B, H_kv, S, D]``
    via ``update(layer_idx, k, v)`` (matching :class:`Qwen38GatedAttention`).
  * **Gated DeltaNet layers** store constant-size recurrent state
    ``(conv_state [B, 1, K-1, C], h_state [B*H_v, 1, D_k, D_v])`` via
    ``get_deltanet(layer_idx)`` / ``update_deltanet(layer_idx, conv, h)``.

Because 75% of the stack has constant O(1) state size independent of sequence
length, hybrid rollouts remain memory-bounded even at 32k–150k context.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import ttml
import ttnn


class Qwen38HybridCache:
    """Per-layer hybrid cache for :class:`Qwen38Transformer` prefill + decode."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self._kv: Dict[int, Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]] = {}
        self._deltanet: Dict[int, Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]] = {}
        self._seq_len: int = 0

    def get_seq_length(self) -> int:
        return self._seq_len

    def update(
        self,
        layer_idx: int,
        key_states: ttml.autograd.Tensor,
        value_states: ttml.autograd.Tensor,
    ) -> Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]:
        """Append ``key_states`` / ``value_states`` ``[B, H_kv, T_new, D]`` along dim 2 and return full ``(K, V)``."""
        t_new = int(key_states.shape()[2])
        if layer_idx not in self._kv:
            k_all = ttml.autograd.create_tensor(ttnn.clone(key_states.get_value()), requires_grad=False)
            v_all = ttml.autograd.create_tensor(ttnn.clone(value_states.get_value()), requires_grad=False)
            self._kv[layer_idx] = (k_all, v_all)
            self._seq_len = max(self._seq_len, t_new)
            return k_all, v_all

        prev_k, prev_v = self._kv[layer_idx]
        k_cat = ttnn.concat([prev_k.get_value(), key_states.get_value()], dim=2)
        v_cat = ttnn.concat([prev_v.get_value(), value_states.get_value()], dim=2)
        k_all = ttml.autograd.create_tensor(k_cat, requires_grad=False)
        v_all = ttml.autograd.create_tensor(v_cat, requires_grad=False)
        self._kv[layer_idx] = (k_all, v_all)
        self._seq_len = max(self._seq_len, int(k_all.shape()[2]))
        return k_all, v_all

    def get_deltanet(self, layer_idx: int) -> Optional[Tuple[ttml.autograd.Tensor, ttml.autograd.Tensor]]:
        """Return ``(conv_state, h_state)`` for DeltaNet ``layer_idx``, or ``None`` before prefill."""
        return self._deltanet.get(layer_idx)

    def update_deltanet(
        self,
        layer_idx: int,
        conv_state: ttml.autograd.Tensor,
        h_state: ttml.autograd.Tensor,
        new_tokens: int = 0,
    ) -> None:
        """Store detached ``(conv_state, h_state)`` for DeltaNet ``layer_idx``."""
        self._deltanet[layer_idx] = (
            ttml.autograd.create_tensor(ttnn.clone(conv_state.get_value()), requires_grad=False),
            ttml.autograd.create_tensor(ttnn.clone(h_state.get_value()), requires_grad=False),
        )
        if not self._kv and new_tokens > 0:
            # Track sequence length even for pure-DeltaNet truncated configs.
            self._seq_len += int(new_tokens)

    def clear(self) -> None:
        """Release all cached KV and recurrent DeltaNet device buffers."""
        self._kv.clear()
        self._deltanet.clear()
        self._seq_len = 0
