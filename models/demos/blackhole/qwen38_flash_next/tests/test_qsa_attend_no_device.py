# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of qsa_attend: the algorithm (parts with a global softmax shift, the row sums as
P x ones, the fp32 merge) against a dense softmax attention in numpy, the tile and order helpers of
``kernels/qsa_attend.h``, and the kernels' argument and include wiring against the builder.

Standard library and numpy only (no ttnn)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

FUSED = Path(__file__).resolve().parents[1] / "ttnn" / "fused" / "qsa_attend"
KERNELS = FUSED / "kernels"
HEADS, HEAD_DIM, SELECTION, PARTS, PART_ENTRIES, MASKED = 6, 256, 2080, 35, 64, 0xFFFFFFFF


def _tile_index(r: int, c: int) -> int:
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)


def _order_key(bits: int) -> int:
    return (~bits & 0xFFFFFFFF) if bits & 0x80000000 else (bits | 0x80000000)


def _attend_parts(q, kv, ids, gate):
    """The kernel's algorithm in numpy (fp32 throughout): per part masked scores and row maxima, m* = max, P, O and
    row sums per part, summed in part order, divided, gated."""

    scores, maxima = [], []
    for p in range(PARTS):
        part_ids = ids[p * PART_ENTRIES : (p + 1) * PART_ENTRIES]
        part_ids = np.concatenate([part_ids, np.full(PART_ENTRIES - len(part_ids), MASKED, np.uint32)])
        valid = part_ids < kv.shape[0]
        rows = np.where(valid[:, None], kv[np.minimum(part_ids, kv.shape[0] - 1)], 0.0).astype(np.float32)
        s = (q @ rows.T) * np.float32(HEAD_DIM**-0.5)
        s[:, ~valid] = -np.inf
        scores.append((s, rows))
        maxima.append(s.max(axis=1))
    m = np.max(np.stack(maxima), axis=0)
    out = np.zeros((HEADS, HEAD_DIM), np.float32)
    sums = np.zeros(HEADS, np.float32)
    for s, rows in scores:
        p = np.exp(s - m[:, None]).astype(np.float32)
        out += p @ rows[:, :HEAD_DIM]
        sums += p.sum(axis=1)
    return out / sums[:, None] * (1.0 / (1.0 + np.exp(-gate)))


def test_parts_with_a_global_shift_equal_dense_softmax_attention() -> None:
    rng = np.random.default_rng(20261107)
    cache = 4096
    kv = rng.normal(size=(cache, 2 * HEAD_DIM)).astype(np.float32)
    q = np.concatenate([np.zeros((HEADS, HEAD_DIM)), rng.normal(size=(HEADS, HEAD_DIM)) * 3], axis=1).astype(np.float32)
    gate = rng.normal(size=(HEADS, HEAD_DIM)).astype(np.float32)
    for valid in (2080, 2048 + 3, 97, 1):
        ids = np.full(SELECTION, MASKED, np.uint32)
        ids[:valid] = rng.choice(cache, size=valid, replace=False)
        ids[rng.choice(valid, size=valid // 10, replace=False)] = MASKED if valid > 10 else ids[0]
        keep = ids[ids != MASKED]
        s = (q @ kv[keep].T) * HEAD_DIM**-0.5
        p = np.exp(s - s.max(axis=1, keepdims=True))
        dense = (p @ kv[keep][:, :HEAD_DIM]) / p.sum(axis=1, keepdims=True) * (1 / (1 + np.exp(-gate)))
        np.testing.assert_allclose(_attend_parts(q, kv, ids, gate), dense, rtol=2e-5, atol=2e-6)


def test_tile_index_and_order_key() -> None:
    seen = {_tile_index(r, c) for r in range(32) for c in range(32)}
    assert seen == set(range(1024))
    assert _tile_index(0, 16) == 256 and _tile_index(16, 0) == 512 and _tile_index(5, 3) == 83
    values = np.array([-np.inf, -3.5, -0.0, 0.0, 1e-30, 2.0, np.inf], np.float32)
    keys = [_order_key(int(b)) for b in values.view(np.uint32)]
    assert keys == sorted(keys) and keys[2] < keys[3]
    header = (KERNELS / "qsa_attend.h").read_text()
    assert "((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)" in header
    assert "bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u)" in header


def test_kernels_read_the_arguments_the_builder_passes() -> None:
    builder = (FUSED / "__init__.py").read_text()
    counts = {
        "part_reader.cpp": 9,
        "part_compute.cpp": 3,
        "part_writer.cpp": 5,
        "max_core.cpp": 2,
        "merge_reader.cpp": 7,
        "merge_compute.cpp": 7,
        "merge_writer.cpp": 5,
    }
    for name, count in counts.items():
        source = (KERNELS / name).read_text()
        indices = sorted({int(i) for i in re.findall(r"get_compile_time_arg_val\((\d+)\)", source)})
        assert indices == list(range(count)), name
        accessor = re.findall(r"TensorAccessorArgs<(\d+)>\(\)", source)
        assert all(int(a) == count for a in accessor), name
        if "compute" in name:
            assert '#include "api/compute/common.h"' in source, name  # tile_regs_* (reg_api.h)
            assert "halfprog.h" not in source and "common_rect.h" not in source, name  # dataflow-only headers
        # the builder passes common runtime args only (program setup cost): unique-arg reads are out of bounds
        assert "get_arg_val<" not in source and "rect_arg(" not in source, name
    # the builder's compile-arg lists, in kernel order
    assert "[CHUNKS, PARTS_X, 0, 0, cache_rows, SELECTION, mode, blocks, score_slice]" in builder
    assert "[CHUNKS, SCALE_BITS, row_sfpu]" in builder and "[PARTS, *MERGE_LAYOUT, row_sfpu]" in builder
    assert "[CHUNKS, PARTS_X, 0, 0, READY_CORES]" in builder
    assert "[PARTS, qg_first, *MERGE_LAYOUT]" in builder and "[PARTS, mode]" in builder
    # CB and semaphore ids: the header's constants equal the builder's table
    header = (KERNELS / "qsa_attend.h").read_text()
    cb_ids = {int(v) for v in re.findall(r"constexpr uint32_t CB_\w+ = (\d+);", header)}
    table = {int(v) for v in re.findall(r"^    \((\d+), (?:BF16|FP32|U32)", builder, re.M)}
    table.add(int(re.search(r"^CB_SCORES = (\d+)", builder, re.M).group(1)))
    assert cb_ids == table
    sems = {int(v) for v in re.findall(r"constexpr uint32_t SEM_\w+ = (\d+);", header)}
    assert sems == set(range(int(re.search(r"^SEMAPHORES = (\d+)", builder, re.M).group(1))))


def _bf16_key(bits: int) -> int:
    return (~bits & 0xFFFF) if bits & 0x8000 else (bits | 0x8000)


def select_topk_list(score_bits, parts=PARTS, topk=512):
    """kernels/select_topk.h in Python: the four rounds over per-part slices; returns the 512-id list."""

    blocks = len(score_bits)
    per_part = -(-blocks // parts)
    slice_ = -(-per_part // 32) * 32
    keys = [_bf16_key(int(b)) for b in score_bits]
    slices = [range(p * slice_, min(blocks, (p + 1) * slice_)) for p in range(parts)]
    hist = [0] * 256
    for k in keys:
        hist[k >> 8] += 1
    above, b1 = 0, 255
    while not (above + hist[b1] >= topk or b1 == 0):
        above += hist[b1]
        b1 -= 1
    lo = [0] * 256
    for k in keys:
        if k >> 8 == b1:
            lo[k & 0xFF] += 1
    greater, b2 = above, 255
    while not (greater + lo[b2] >= topk or b2 == 0):
        greater += lo[b2]
        b2 -= 1
    key = (b1 << 8) | b2
    out = [None] * topk
    g, t = 0, greater
    for sl in slices:
        gp, tp = g, t
        for i in sl:
            if keys[i] > key:
                out[gp] = i
                gp += 1
            elif keys[i] == key and tp < topk:
                out[tp] = i
                tp += 1
        g += sum(keys[i] > key for i in sl)
        t += sum(keys[i] == key for i in sl)
    return out


def test_select_topk_list_is_the_top_512_set_with_lowest_index_ties() -> None:
    rng = np.random.default_rng(7)
    for blocks, ties in ((8192, False), (4096, True), (512, False), (32768, True)):
        values = rng.normal(size=blocks).astype(np.float32)
        if ties:
            values = np.round(values * 4) / 4  # heavy ties
        values[blocks // 2 :] = np.where(
            rng.random(blocks - blocks // 2) < 0.5, -3.3895313892515355e38, values[blocks // 2 :]
        )
        bits = (values.view(np.uint32) >> 16).astype(np.uint32)  # bf16 truncation of the values
        as_bf16 = (bits << 16).view(np.float32)
        out = select_topk_list(bits)
        assert None not in out and len(set(out)) == 512
        order = sorted(range(blocks), key=lambda i: (-as_bf16[i], i))
        assert set(out) == set(order[:512]), blocks
