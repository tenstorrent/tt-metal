# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch.nn.functional as F

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import (
    ACTIVATION,
    ACTIVATION_MEMORY_CONFIG,
    WEIGHT_DTYPE,
    as_weight,
    matmul_compute_config,
)


def linear_weight(state_dict, name, in_features=None, out_features=None):
    """HF ``[out, in]`` weight -> ``[in, out]``, zero-padded to the given sizes."""
    w = state_dict[f"{name}.weight"].T
    in_pad = (in_features or w.shape[0]) - w.shape[0]
    out_pad = (out_features or w.shape[1]) - w.shape[1]
    return F.pad(w, (0, out_pad, 0, in_pad)).contiguous()


def linear_bias(state_dict, name, out_features=None):
    b = state_dict[f"{name}.bias"]
    return F.pad(b, (0, (out_features or b.shape[0]) - b.shape[0]))


class TtMLP(LightweightModule):
    """fc1 -> GELU -> fc2. A hidden size that is not whole tiles is zero-padded; GELU(0) = 0 keeps the pad inert.

    Consumes its input: it is freed once fc1 has read it, to make room in L1 for fc2.
    """

    def __init__(self, device, state_dict, fc1, fc2, hidden_features, activation=ACTIVATION, weight_dtype=WEIGHT_DTYPE):
        super().__init__()
        self.activation = activation
        self.w1 = as_weight(linear_weight(state_dict, fc1, out_features=hidden_features), device, weight_dtype)
        self.b1 = as_weight(linear_bias(state_dict, fc1, out_features=hidden_features), device)
        self.w2 = as_weight(linear_weight(state_dict, fc2, in_features=hidden_features), device, weight_dtype)
        self.b2 = as_weight(linear_bias(state_dict, fc2), device)
        self.compute_config = matmul_compute_config(device)

    def forward(self, x):
        h = ttnn.linear(
            x,
            self.w1,
            bias=self.b1,
            activation=self.activation,
            dtype=ttnn.bfloat16,
            memory_config=ACTIVATION_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(x)
        out = ttnn.linear(
            h,
            self.w2,
            bias=self.b2,
            dtype=ttnn.bfloat16,
            memory_config=ACTIVATION_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(h)
        return out
