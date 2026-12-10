# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a tensor lives, as two words an op's support check can compare.

    memory_config   "DRAM" | "L1"                                        the buffer
                    ("host" for a tensor that is on no device, where the op asks for that)
    sharding        "interleaved" | "height" | "width" | "block" | "nd"  how the buffer is laid out
"""

from __future__ import annotations

HOST = "host"
SHARDINGS = ("interleaved", "height", "width", "block", "nd")


def _tail(value) -> str:
    """`BufferType.L1` / `TensorMemoryLayout::HEIGHT_SHARDED` -> `L1` / `HEIGHT_SHARDED`."""
    return str(value).replace("::", ".").rsplit(".", 1)[-1]


def on_host(tensor) -> bool:
    """Whether a tensor is a host tensor: one whose `storage_type()` says so. (A host tensor still answers
    `memory_config()`, with the default config, which is DRAM: that is where it would go, not where it is.)"""
    storage = getattr(tensor, "storage_type", None)
    return callable(storage) and _tail(storage()).upper() == "HOST"


def memory_axes(tensor, host: bool = False) -> dict:
    """{"memory_config": buffer, "sharding": layout} of a tensor.

    With `host`, a tensor that is on no device reads as {"memory_config": "host", "sharding": "interleaved"}:
    for an op that takes such a tensor. Without it a host tensor reads as its memory config says, which is
    the default one: DRAM, interleaved."""
    if host and on_host(tensor):
        return {"memory_config": HOST, "sharding": "interleaved"}
    config = tensor.memory_config()
    buffer, layout = _tail(config.buffer_type), _tail(config.memory_layout)
    layout = layout.lower().replace("_sharded", "")
    return {"memory_config": buffer.upper(), "sharding": layout if layout in SHARDINGS else layout or "interleaved"}
