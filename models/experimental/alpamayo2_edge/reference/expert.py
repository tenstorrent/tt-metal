# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge action expert in PyTorch: the chain of thought's KV cache in, actions out.

Follows ``Alpamayo2Edge._sample_actions`` in NVlabs ``alpamayo2-edge``. ``n_waypoints`` action tokens go
through a decoder with the language model's architecture, narrower; its layer i attends, without a
causal mask, to the language model's layer i cache up to the end of the chain of thought and to the
action tokens. The cache is not extended: every flow step conditions on the chain of thought only.
Euler steps integrate the decoder's velocity from noise (t = 0) to actions (t = 1).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.experimental.alpamayo2_edge.config import ActionConfig, TextConfig
from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin
from models.experimental.alpamayo2_edge.reference.text import (
    KVCache,
    TextAttention,
    TextDecoderLayer,
    TextRMSNorm,
    apply_rotary,
)
from models.experimental.alpamayo2_edge.weights import expert_state_dicts


class FourierEncoder(nn.Module):
    """A scalar -> ``[sin | cos]`` at ``dim // 2`` log-spaced frequencies in ``[1, max_freq]``, times sqrt(2)."""

    def __init__(self, dim: int, max_freq: float):
        super().__init__()
        # The checkpoint does not hold the frequencies; upstream rebuilds them from the config.
        self.register_buffer(
            "freqs", torch.logspace(0, math.log10(max_freq), steps=dim // 2)[None, :], persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        arg = x[..., None] * self.freqs * 2 * torch.pi
        return torch.cat([torch.sin(arg), torch.cos(arg)], -1) * math.sqrt(2)


class ActionInProj(nn.Module):
    """Noisy actions ``[n_waypoints, action_dim]`` at flow time ``t`` -> action tokens ``[n_waypoints, hidden]``:
    Fourier features of each action value and of ``t``, an MLP and a LayerNorm. Module names follow the
    checkpoint's ``expert.action_in_proj.*``."""

    def __init__(self, config: ActionConfig, hidden_size: int):
        super().__init__()
        self.sinus = nn.ModuleList(
            FourierEncoder(config.fourier_feats, config.max_freq) for _ in range(config.action_dim)
        )
        self.timestep_fourier_encoder = FourierEncoder(config.fourier_feats, config.max_freq)
        width = config.in_proj_hidden
        layers: list[nn.Module] = [nn.Linear(config.fourier_feats * (config.action_dim + 1), width), nn.SiLU()]
        for i in range(config.in_proj_layers):
            last = i == config.in_proj_layers - 1
            layers += [TextRMSNorm(width, config.in_proj_norm_eps), nn.Linear(width, hidden_size if last else width)]
            if not last:
                layers.append(nn.SiLU())
        self.encoder = nn.Module()
        self.encoder.trunk = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor, t: float) -> torch.Tensor:
        n_waypoints = x.shape[0]
        action_features = torch.cat([encoder(x[:, i]) for i, encoder in enumerate(self.sinus)], dim=-1)
        time_features = self.timestep_fourier_encoder(torch.tensor([t])).expand(n_waypoints, -1)
        return self.norm(self.encoder.trunk(torch.cat([action_features, time_features], dim=-1)))


class ExpertAttention(TextAttention):
    """The language model's attention without a causal mask, over a cache prefix and its own tokens; it
    does not write to the cache."""

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, prefix: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        seq_len = x.shape[0]

        def heads(t, n):
            return t.reshape(seq_len, n, self.head_dim).transpose(0, 1)

        q = apply_rotary(heads(self.q_proj(x), self.num_heads), cos, sin)
        k = apply_rotary(heads(self.k_proj(x), self.num_kv_heads), cos, sin)
        v = heads(self.v_proj(x), self.num_kv_heads)
        k = torch.cat([prefix[0], k], dim=1)
        v = torch.cat([prefix[1], v], dim=1)
        groups = self.num_heads // self.num_kv_heads
        out = F.scaled_dot_product_attention(q, k.repeat_interleave(groups, dim=0), v.repeat_interleave(groups, dim=0))
        return self.o_proj(out.transpose(0, 1).reshape(seq_len, -1))


class ExpertDecoderLayer(TextDecoderLayer):
    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = ExpertAttention(config, layer_idx)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, prefix: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, prefix)
        return x + self.mlp(self.post_attention_layernorm(x))


class ActionExpert(nn.Module):
    """``expert.*``: the action input projection, the decoder and the action output projection."""

    def __init__(self, config: TextConfig, action_config: ActionConfig):
        super().__init__()
        self.config = config
        self.action_config = action_config
        self.action_in_proj = ActionInProj(action_config, config.hidden_size)
        self.layers = nn.ModuleList([ExpertDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = TextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.action_out_proj = nn.Linear(config.hidden_size, action_config.action_dim)

    @classmethod
    def from_checkpoint(cls, config: TextConfig, action_config: ActionConfig) -> "ActionExpert":
        """The expert in float32 on the checkpoint's weights, down to ``config``'s decoder layers."""
        model = cls(config, action_config)
        decoder, in_proj, out_proj = expert_state_dicts(config)
        model.load_state_dict(
            {
                **decoder,
                **{f"action_in_proj.{k}": v for k, v in in_proj.items()},
                **{f"action_out_proj.{k}": v for k, v in out_proj.items()},
            }
        )
        return model.float().eval()

    def velocity(
        self, x: torch.Tensor, t: float, cache: KVCache, prefix_len: int, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """The flow's velocity ``[n_waypoints, action_dim]`` at actions ``x`` and time ``t``, attending to
        the first ``prefix_len`` cache rows of each layer; ``cos``, ``sin`` are the action tokens' rotary
        tables."""
        h = self.action_in_proj(x, t)
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, (cache.keys[i][:, :prefix_len], cache.values[i][:, :prefix_len]))
        return self.action_out_proj(self.norm(h))

    def sample(self, noise: torch.Tensor, cache: KVCache, prefix_len: int, rope_delta: int) -> torch.Tensor:
        """Actions ``[n_waypoints, action_dim]``: ``flow_steps`` Euler steps from ``noise`` at t = 0 to t = 1.
        The action tokens continue the chain of thought's positions at ``prefix_len``."""
        cos, sin = mrope_cos_sin(self.config, expert_positions(prefix_len, rope_delta, noise.shape[0]))
        times = flow_times(self.action_config.flow_steps)
        x = noise
        for t, t_next in zip(times, times[1:]):
            x = x + (t_next - t) * self.velocity(x, float(t), cache, prefix_len, cos, sin)
        return x


def flow_times(steps: int) -> torch.Tensor:
    """The Euler steps' start times and the end time, ``[steps + 1]`` float32 as upstream's ``linspace``:
    the step sizes are not exactly ``1 / steps``."""
    return torch.linspace(0.0, 1.0, steps + 1)


def expert_positions(prefix_len: int, rope_delta: int, n: int) -> torch.Tensor:
    """M-RoPE positions ``[3, n]`` of the action tokens: the positions the next ``n`` generated tokens
    after a ``prefix_len``-row cache would take."""
    return (torch.arange(n) + prefix_len + rope_delta).expand(3, n)
