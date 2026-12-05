# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-35B-A3B Gated-DeltaNet dimensions at TP4 for the b2-gdn task, derived from ``Qwen4Config`` (PKG-SKELETON).

The config is read from the checkpoint snapshot's config.json (``QWEN4_CHECKPOINT`` or the local HF cache snapshot);
every other file of the task imports its dimensions from here, so this is the only place that knows where they come
from.
"""

import os
from pathlib import Path

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config

SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
)
CONFIG = Qwen4Config.from_json(Path(os.environ.get("QWEN4_CHECKPOINT", SNAPSHOT)) / "config.json")
TP = 4
_CHIP = CONFIG.gdn_per_chip(TP)

HIDDEN = CONFIG.hidden_size
QK_HEADS_TOTAL, VALUE_HEADS_TOTAL = CONFIG.gdn_qk_heads, CONFIG.gdn_value_heads
HEAD_DIM = CONFIG.gdn_key_head_dim
assert CONFIG.gdn_value_head_dim == HEAD_DIM  # the fused kernel's 4 x 4 tile blocks assume square heads of 128
assert HEAD_DIM == 128
CONV_KERNEL = CONFIG.gdn_conv_kernel
assert CONV_KERNEL == 4  # four ring slots / taps
RMS_EPS = CONFIG.rms_norm_eps
OUTPUT_GATE = CONFIG.gdn_output_gate

HEADS = _CHIP.value_heads  # 8 value heads per chip
QK_HEADS = _CHIP.qk_heads  # 4 q/k heads per chip
GQA = CONFIG.gdn_gqa  # 2: k-head i serves v-heads 2i, 2i + 1
QK_WIDTH = _CHIP.qk_width  # 512
VALUE_WIDTH = _CHIP.value_width  # 1024
QKV_WIDTH = _CHIP.qkv_width  # 2048 conv channels per chip
USERS = 32
STATE_BYTES_PER_LAYER = USERS * HEADS * HEAD_DIM * HEAD_DIM * 4  # fp32 [32, 8, 128, 128] = 16.78 MB

# DRAM peaks for the bound (GB/s per chip). The bound is state read + write = 2 x STATE_BYTES_PER_LAYER.
# coordinator correction 2026-12-05: B1-PEAKS measured DRAM-sharded streaming 452-460 GB/s (b1/stock_sweep.jsonl,
# pipe3 variants) vs 352-391 for interleaved ttnn.matmul; the state tensor's layout decides which one applies.
# b1/hw.json (B1-PEAKS): custom bank-local stream 511.5 GB/s measured; stock DRAM-sharded pipelined matmul 455-474; stock interleaved matmul 360.5
PEAK_GBPS = {"sharded_stream": 455.0, "interleaved_matmul": 360.0, "custom_stream_measured": 511.5}


def bound_us(peak_gbps: float = PEAK_GBPS["sharded_stream"], extra_bytes: int = 0) -> float:
    """State read + write (+ ``extra_bytes``) over ``peak_gbps``, in microseconds."""
    return (2 * STATE_BYTES_PER_LAYER + extra_bytes) / (peak_gbps * 1e3)
