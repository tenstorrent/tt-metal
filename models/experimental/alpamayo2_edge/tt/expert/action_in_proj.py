# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.common.action import flow_times, fourier_features, fourier_freqs
from models.experimental.alpamayo2_edge.common.config import ActionConfig
from models.experimental.alpamayo2_edge.tt.expert.model_config import (
    ACTION_DTYPE,
    ACTION_PROJ_MATMUL,
    EXPERT_MEMORY_CONFIG,
    expert_norm_program_config,
)
from models.experimental.alpamayo2_edge.tt.model_config import matmul_compute_config, norm_compute_config
from models.experimental.alpamayo2_edge.tt.weights import as_bias, as_norm_weight, as_weight, linear_bias, linear_weight


class TtActionInProj(LightweightModule):
    """Noisy actions ``[1, 1, n_waypoints, action_dim]`` fp32 at flow step ``step`` -> action tokens
    ``[1, 1, n_waypoints, hidden]``: upstream's ``PerWaypointActionInProjV2``.

    The first linear reads the actions' Fourier features and the flow time's. The time takes one value
    per Euler step, so its features' share of that linear, with the bias, is a bias per step computed
    here. The actions' features are computed in fp32: each value repeats once per feature, scaled by
    its frequency and reduced to its fractional turn, the sign kept as the sine repeats every turn,
    then ``sin`` in bf16; the cosine columns are sines a quarter turn ahead, and the features' sqrt(2)
    scales the linear's weight instead.
    """

    def __init__(self, device, config: ActionConfig, state_dict: dict):
        super().__init__()
        self.repeats = config.fourier_feats
        n_action = config.fourier_feats * config.action_dim
        # The time biases are computed in fp32, as upstream computes the features.
        first = linear_weight(state_dict, "encoder.trunk.0").float()
        freqs = fourier_freqs(config.fourier_feats, config.max_freq)
        time_features = fourier_features(flow_times(config.steps)[:-1], config.fourier_feats, config.max_freq)
        time_biases = time_features @ first[n_action:] + linear_bias(state_dict, "encoder.trunk.0").float()
        self.time_biases = [as_bias(bias, device) for bias in time_biases]
        self.action_weight = as_weight(first[:n_action] * math.sqrt(2), device)

        half = config.fourier_feats // 2
        columns_freqs = torch.cat([freqs, freqs]).repeat(config.action_dim)
        columns_phase = torch.cat([torch.zeros(half), torch.full((half,), 0.25)]).repeat(config.action_dim)

        def row(t):
            return ttnn.from_torch(t.reshape(1, 1, 1, -1), dtype=ACTION_DTYPE, layout=ttnn.TILE_LAYOUT, device=device)

        self.freqs = row(columns_freqs)
        # In turns, so the quarter-turn offset adds before the one turn is scaled to radians.
        self.phase = row(columns_phase)

        # The trunk after the first linear: (RMSNorm, linear) per encoder layer, a SiLU between them. In the
        # checkpoint's ``encoder.trunk`` the first linear is 0 and its SiLU 1, then layer i's RMSNorm is
        # 2 + 3i, its linear 3 + 3i and the SiLU after it 4 + 3i.
        self.trunk = []
        for i in range(config.in_proj_layers):
            norm, linear = f"encoder.trunk.{2 + 3 * i}", f"encoder.trunk.{3 + 3 * i}"
            self.trunk.append(
                (
                    as_norm_weight(state_dict[f"{norm}.weight"], device),
                    as_weight(linear_weight(state_dict, linear), device),
                    as_bias(linear_bias(state_dict, linear), device),
                )
            )
        self.trunk_norm_eps = config.in_proj_norm_eps
        self.out_norm_eps = config.in_proj_out_norm_eps
        self.out_norm_weight = as_norm_weight(state_dict["norm.weight"], device)
        self.out_norm_bias = as_norm_weight(state_dict["norm.bias"], device)
        self.matmul_compute_config = matmul_compute_config(device)
        self.norm_compute_config = norm_compute_config(device)
        grid = device.compute_with_storage_grid_size()
        self.grid = ttnn.CoreGrid(x=grid.x, y=grid.y)

    def _features(self, x):
        """The actions' Fourier features over sqrt(2), ``[1, 1, n_waypoints, fourier_feats * action_dim]`` bf16."""
        repeated = ttnn.repeat_interleave(x, self.repeats, dim=3)
        turns = ttnn.multiply(
            repeated,
            self.freqs,
            activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.FRAC)],
            memory_config=EXPERT_MEMORY_CONFIG,
        )
        ttnn.deallocate(repeated)
        out = ttnn.add(
            turns,
            self.phase,
            activations=[
                ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, 2 * math.pi),
                ttnn.UnaryWithParam(ttnn.UnaryOpType.SIN),
            ],
            dtype=ttnn.bfloat16,
            memory_config=EXPERT_MEMORY_CONFIG,
        )
        ttnn.deallocate(turns)
        return out

    def forward(self, x, step: int):
        """Does not consume ``x``."""
        features = self._features(x)
        rows = features.shape[-2]
        silu = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
        h = ttnn.linear(
            features,
            self.action_weight,
            bias=self.time_biases[step],
            activation="silu",
            memory_config=EXPERT_MEMORY_CONFIG,
            compute_kernel_config=self.matmul_compute_config,
        )
        ttnn.deallocate(features)
        for i, (norm_weight, weight, bias) in enumerate(self.trunk):
            normed = ttnn.rms_norm(
                h,
                epsilon=self.trunk_norm_eps,
                weight=norm_weight,
                program_config=expert_norm_program_config(rows, h.shape[-1]),
                memory_config=EXPERT_MEMORY_CONFIG,
                compute_kernel_config=self.norm_compute_config,
            )
            ttnn.deallocate(h)
            last = i == len(self.trunk) - 1
            h = ttnn.linear(
                normed,
                weight,
                bias=bias,
                program_config=ACTION_PROJ_MATMUL.program_config(
                    rows, weight.shape[-1], self.grid, None if last else silu
                ),
                memory_config=EXPERT_MEMORY_CONFIG,
                compute_kernel_config=self.matmul_compute_config,
            )
            ttnn.deallocate(normed)
        out = ttnn.layer_norm(
            h,
            epsilon=self.out_norm_eps,
            weight=self.out_norm_weight,
            bias=self.out_norm_bias,
            program_config=expert_norm_program_config(rows, h.shape[-1]),
            memory_config=EXPERT_MEMORY_CONFIG,
            compute_kernel_config=self.norm_compute_config,
        )
        ttnn.deallocate(h)
        return out
