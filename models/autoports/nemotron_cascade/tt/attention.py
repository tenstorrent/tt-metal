# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cascade paged decode attention, integrated in the decoder's three kernels.

The QKV projection is tiled [32, 1280] with 8 local Q heads and one
replicated K/V head on each rank. The checkpoint has no position rotation.
Only 128-token pages are supported. Unallocated cache rows are never used.
"""

import os

import ttnn


def projection_mode():
    mode = int(os.getenv("CASCADE_WIDE_ATTENTION", "4"))
    if mode not in (0, 1, 2, 3, 4):
        raise ValueError(
            "Use 0 for BF16, 1 for split normalized inputs, 2 adds split mixed output, 3 adds split Q, 4 adds K8-aligned splits for RMS and O"
        )
    return mode


def query_bits():
    """Fractional bits retained in the per-eight-channel query grid in mode 4."""
    bits = int(os.getenv("CASCADE_QUERY_BITS", "5"))
    if bits not in range(7):
        raise ValueError("Use 0 for BF16 components or a Q grid with 1..6 fractional bits")
    return bits


def key_bits():
    """Use all four score products when changing the K grid on split layers."""
    bits = int(os.getenv("CASCADE_KEY_BITS", "5"))
    if bits not in range(7):
        raise ValueError("Use 0 for nearest BF16 keys or a K grid with 1..6 fractional bits")
    return bits


def round_query():
    """Approximate the fourth score product with a combined query operand."""
    enabled = int(os.getenv("CASCADE_ROUND_QUERY", "0"))
    if enabled not in (0, 1):
        raise ValueError("CASCADE_ROUND_QUERY should be 0 or 1")
    return bool(enabled)


def qk_clip():
    """Protect the leading product from a grid rounding across an exponent boundary."""
    flag = int(os.getenv("CASCADE_QK_CLIP", "1"))
    if flag not in (0, 1):
        raise ValueError("CASCADE_QK_CLIP expects 0 or 1")
    if flag and (projection_mode() != 4 or query_bits() != 5 or key_bits() != 5 or round_query()):
        raise ValueError("QK clipping requires mode 4, Q5, K5 and all four products")
    return bool(flag)


def split_keys():
    active = {int(i) for i in os.environ.get("CASCADE_SPLIT_KEYS", "5,12,19,26,33,42").split(",") if i}
    if not active.issubset((5, 12, 19, 26, 33, 42)) or active and projection_mode() < 3:
        raise ValueError("Split K requires attention layer numbers and CASCADE_WIDE_ATTENTION >=3")
    return active


def split_values():
    active = {int(i) for i in os.environ.get("CASCADE_SPLIT_VALUES", "5,12,19,26,33,42").split(",") if i}
    if not active.issubset(split_keys()):
        raise ValueError("Split V requires the corresponding split K cache")
    return active


def _pv_setting():
    mode = int(os.getenv("CASCADE_PV_MODE", "2"))
    if mode not in (0, 2):
        raise ValueError("CASCADE_PV_MODE expects 0 or 2")
    return mode


PV_GRIDS = {"3x8", "4x16", "5x0"}


def pv_defines():
    grid = os.getenv("CASCADE_PV_GRID", "5x0")
    if grid not in PV_GRIDS:
        raise ValueError("Expected a supported CASCADE_PV_GRID (fractional bits x positions)")
    defines = [("GQA_PAIRED_PV", "1")]
    if grid != "3x8":
        bits, width = grid.split("x")
        defines.extend([("GQA_PV_BITS", bits), ("GQA_PV_WIDTH", width)])
    return defines


def pv_layers():
    choices = os.getenv("CASCADE_PV_LAYERS", "5,12,19,26,33,42")
    mode = _pv_setting()
    if not mode:
        if choices:
            raise ValueError("CASCADE_PV_LAYERS requires CASCADE_PV_MODE=2")
        return set()
    allowed = split_values()
    selected = {int(i) for i in choices.split(",") if i} if choices else allowed
    if not selected or not selected.issubset(allowed):
        raise ValueError("Paired PV requires selected split-value layers")
    return selected


class Cache(list):
    """Pin the arithmetic to the owning layer for both prompt and decode."""

    def __init__(self, buffers, index):
        super().__init__(buffers)
        self.pv = 2 if index in pv_layers() else 0


def pv_mode(aux):
    # Independent single-layer probes pass explicit K/V lists.
    mode = aux.pv if isinstance(aux, Cache) else _pv_setting()
    if mode and (projection_mode() != 4 or os.getenv("CASCADE_UNITY", "0") != "0"):
        raise ValueError("Paired PV requires mode 4 and the baseline correction")
    return mode


def cbs():
    # CB 10..12 carry the position, head-major query, and writer metadata.
    # 13/14 double-buffer one 128x128 K/V per worker. 15 is the tail mask.
    bf = {10: 1, 11: 4, 12: 1, 13: 32, 14: 32, 15: 4, 28: 4, 29: 1, 30: 17, 31: 1}
    # 16: scores, 17..19: accumulated max/sum/output, 20..22: new state,
    # 23..25: child state, 26: page factor. Keep CB27 for exact
    # comparisons against the previous two-factor kernel.
    fp = {16: 4, 17: 1, 18: 1, 19: 4, 20: 1, 21: 1, 22: 4, 23: 1, 24: 1, 25: 4, 26: 1, 27: 1}
    # A worker owns at most 16 virtual leaves, retaining one left
    # partial per level while evaluating the matching right subtree.
    for base in (37, 40, 43, 46):
        fp.update({base: 1, base + 1: 1, base + 2: 4})
    return {i: (n, ttnn.bfloat16) for i, n in bf.items()} | {i: (n, ttnn.float32) for i, n in fp.items()}


def unpack_modes():
    # The FPU consumes exp(scores) for P @ V. Score math uses explicit FP32
    # loads, as in sdpa_decode. All online-state operands must keep 32 bits.
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in (*range(17, 28), *range(37, 49)):
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    return modes


def prepare(mesh, pages, block, *, split_key=False, split_value=False, index=None):
    if split_value and not split_key:
        raise ValueError("The V residual is only produced with split keys")
    if block != 128 or pages <= 0:
        raise ValueError("Cascade requires a non-empty pool with block_size=128")
    buffers = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([pages, block, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(2 + int(split_key) + int(split_value))
    ]
    return buffers if index is None else Cache(buffers, index)
