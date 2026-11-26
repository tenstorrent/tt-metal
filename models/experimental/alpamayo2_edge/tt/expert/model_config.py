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
