# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Device-side in-place zeroing of the decode state (``QWEN4_RESET=device``; ``QWEN4_RESET=host`` = the old per-layer upload of host zero tensors, kept as the fallback).

The default is per model (``Qwen4Model.RESET_DEFAULT``, applied by ``model_default`` while its ``reset_state`` runs): the plain ``Qwen4Model`` is ``device`` (chip gate R, B=4 and B=32: bit-identical state and tokens,
2.8 s -> 0.011 s); the MTP models (``MtpV2Model`` + its V2 PLE-lane ring, ``MtpModel``) stay ``host`` until a chip check.  An explicit ``QWEN4_RESET`` always wins, in both directions; outside a model's reset: ``host``.

``Qwen4Model.reset_state`` costs ~2.5 s per batch (measured, ``reset_s`` of the TTFT sweeps: 2.45-2.66 s at every B and n, allocated context 8192): every layer builds host zero tensors
(GDN: a fresh fp32 [rows, 8, 128, 128] state per layer + a 4-slot conv ring; QSA: the whole KV / index / ring pool) and copies them to the device.  ``zero_`` writes the zeros on the
device into the EXISTING buffer (same address, +0.0 bits, no host tensor): ``ttnn.fill(t, 0.0, output_tensor=t)`` (the in-repo KV-cache reset idiom), else ``zeros_like`` + ``copy``.
Both are bit-zero and address-preserving on every state kind (ttsim probe: bf16 RM KV, bf16 TILE index / ring, bf16 L1 conv ring, fp32 DRAM-height-sharded GDN state).
"""

import contextlib
import os

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool

ENV = "QWEN4_RESET"
METHOD_ENV = "QWEN4_RESET_METHOD"  # "copy": always zeros_like + copy (gate R measures what the fallback costs); anything else: fill first
STATS = {"fill": 0, "zeros_like_copy": 0, "fallback": 0}
_method: dict = {}  # (dtype, layout, memory config) -> the method that worked
_default = ["host"]  # what an unset QWEN4_RESET means right now (``model_default``)


@contextlib.contextmanager
def model_default(mode: str):
    """``mode`` ('device' | 'host') is what an unset ``QWEN4_RESET`` means inside the block (one model's ``reset_state``)."""
    old, _default[0] = _default[0], mode
    try:
        yield
    finally:
        _default[0] = old


def device() -> bool:
    return os.environ.get(ENV, _default[0]) == "device"


def zero_(t) -> str:
    """Zero the existing device tensor ``t`` in place without any host tensor; returns the method used.  An FP8 tensor (the P2 KV pool): ``fill`` / ``zeros_like`` refuse it, so zero blocks are written (``kv_pool.zero_``)."""
    if kv_pool.is_fp8(t):
        STATS["fp8_blocks"] = STATS.get("fp8_blocks", 0) + 1
        return kv_pool.zero_(t)
    key = (str(t.dtype), str(t.layout), repr(t.memory_config()))
    if os.environ.get(METHOD_ENV) != "copy" and _method.get(key, "fill") == "fill":
        try:
            ttnn.fill(t, 0.0, output_tensor=t)
            _method[key] = "fill"
            STATS["fill"] += 1
            return "fill"
        except RuntimeError:  # the op refused this layout when it validated (nothing ran): remember and use the copy
            _method[key] = "zeros_like_copy"
            STATS["fallback"] += 1
    z = ttnn.zeros_like(t, memory_config=t.memory_config())
    try:
        ttnn.copy(z, t)
    finally:
        ttnn.deallocate(z)
    STATS["zeros_like_copy"] += 1
    return "zeros_like_copy"
