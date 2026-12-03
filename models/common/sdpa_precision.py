# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The prefill SDPA precision recipe that matches a compute_kernel_config."""

import ttnn


def sdpa_precision_for(compute_kernel_config):
    """Prefill SDPA ignores compute_kernel_config. This returns the recipe matching what the config ran: FP32 DEST at
    HiFi3 / HiFi4 -> ACCURATE, FP32 DEST at HiFi2 / LoFi -> BALANCED, no FP32 DEST (or no config) -> None, the op's
    default recipe."""
    if compute_kernel_config is None or not compute_kernel_config.fp32_dest_acc_en:
        return None
    if compute_kernel_config.math_fidelity in (ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi4):
        return ttnn.SDPAPrecision.ACCURATE
    return ttnn.SDPAPrecision.BALANCED
