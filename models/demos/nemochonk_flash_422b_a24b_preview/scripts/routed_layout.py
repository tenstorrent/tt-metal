# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Uniform, prompt-independent routed weight layouts for Flash."""

# (256-input W1 blocks, 64-input W2 blocks per K-split worker).
PAIR_BLOCKS = {"half-both": (3, 7), "wide-both": (5, 12), "full-both": (6, 14)}
CHECKPOINT_CONVERSIONS = {mode: f"{mode}-v1" for mode in ("projected", "half-w1", *PAIR_BLOCKS)}
