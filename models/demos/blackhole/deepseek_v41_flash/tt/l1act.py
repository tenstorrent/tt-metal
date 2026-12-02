# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_L1_ACT=1 (dround, default off): short-lived decode activations that the model's own generic_op kernels produce / consume through TensorAccessor (buffer-type agnostic) are
allocated in L1 interleaved instead of DRAM interleaved: the attn_front out-args (qr / kv / q), the skinny wo partial and the moe_tail output (both read by the fused tail). Same kernels,
same bits; only the placement changes (see dsv4-logs/program/dround/L1_ACT_PLAN.md)."""
import os

import ttnn


def on():
    return os.environ.get("DSV41_L1_ACT", "0") == "1"


def mc():
    """memory config of a short-lived activation buffer"""
    return ttnn.L1_MEMORY_CONFIG if on() else ttnn.DRAM_MEMORY_CONFIG
