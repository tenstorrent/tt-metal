# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill custom-op descriptor cache (QWEN4_PF_DESC_CACHE, default on; 0 reverts).

A short prefill is host-bound: each custom op (GR head / mid / tail, inject, QSA copies / selection / scores, ...)
rebuilds its ProgramDescriptor in Python on every call (runtime args per core over ~130 cores, CB and kernel
descriptors), ~0.3-0.5 ms per call, ~80-200 calls per prefill. The descriptor is a pure function of the op's
structural inputs (shapes, flags) and the buffer addresses / scalars in its runtime args, and DRAM addresses repeat
across layers and requests (the same allocation sequence per layer). get() returns the descriptor built for the same
key earlier, so a hit skips the whole Python build; the device program and its runtime args are identical by
construction (bitwise neutral). The key MUST hold every input the build reads: callers pass the exact runtime-arg
inputs (addresses, scalars) and the structural parameters.
"""

from __future__ import annotations

import os
from collections import OrderedDict

ENABLED = (
    os.environ.get("QWEN4_PF_DESC_CACHE", "1") == "1"
)  # default on (pf_desc_ab: bitwise, -63..70 ms at 150 tokens); 0 reverts
MAXN = int(os.environ.get("QWEN4_PF_DESC_CACHE_N", "8192"))
_C: OrderedDict = OrderedDict()
stats = dict(hit=0, miss=0)


def get(key, build):
    """the descriptor for key (a hashable tuple of every input of build()), built by build() on a miss"""
    if not ENABLED:
        return build()
    p = _C.get(key)
    if p is not None:
        _C.move_to_end(key)
        stats["hit"] += 1
        return p
    stats["miss"] += 1
    p = build()
    _C[key] = p
    if len(_C) > MAXN:
        _C.popitem(last=False)
    return p


def clear():
    _C.clear()
