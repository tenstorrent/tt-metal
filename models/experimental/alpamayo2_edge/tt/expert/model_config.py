# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Layouts of the TTNN action expert.

The expert runs one row per waypoint, its activations in L1. The actions the flow integrates stay
fp32 between steps: the Fourier features take sines of up to ``2 * pi * max_freq`` times an action,
which bf16 cannot resolve.
"""

import ttnn

EXPERT_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
ACTION_DTYPE = ttnn.float32
# The action tokens are one query chunk; key chunks are a first setting, not measured.
SDPA_EXPERT_Q_CHUNK = 64
SDPA_EXPERT_K_CHUNK = 256


def sdpa_expert_program_config(device):
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=SDPA_EXPERT_Q_CHUNK,
        k_chunk_size=SDPA_EXPERT_K_CHUNK,
        exp_approx_mode=False,
    )
