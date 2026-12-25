# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Test each two-bank index kernel on one device, supplying the offsets of a selected SP/TP rank."""

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions

pytestmark = [pytest.mark.use_module_device, pytest.mark.skipif(not is_blackhole(), reason="Blackhole prefill")]

CHUNK, SP, TP = 5120, 8, 4
LOCAL = CHUNK // SP
ROWS = LOCAL // TP
BASE = 208 * CHUNK
WINDOW = 128


def _u32(device, values):
    return ttnn.from_torch(values.int(), device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)


def test_prepare_two_bank_window(device):
    """Check window rows and both write bounds at the start, in padding, across a wrap and at a late resume."""
    # (start, real tokens, SP rank, TP rank)
    cases = [
        (0, CHUNK, 0, 0),
        (32, 95, 0, 0),
        (CHUNK - 32, 129, 7, 0),
        (CHUNK, 1, 0, 0),
        (203 * CHUNK + 4 * LOCAL - 32, CHUNK, 3, 2),
    ]
    for start, length, s, t in cases:
        end = start + length
        window_rows, left, right = ttnn.experimental.prepare_two_bank_window(
            _u32(device, torch.tensor([[[[start]]]])),
            _u32(device, torch.tensor([[[[end]]]])),
            _u32(device, torch.tensor([[[[s * LOCAL, t * ROWS]]]])),
            rows=ROWS,
            chunk=CHUNK,
            local=LOCAL,
            base=BASE,
        )
        assert ttnn.to_torch(left).item() == start % CHUNK
        assert ttnn.to_torch(right).item() == start % CHUNK + length
        positions = rotated_chunk_positions(start, SP, LOCAL)[s]
        pos = torch.tensor(positions[t * ROWS : (t + 1) * ROWS]).view(1, 1, ROWS, 1)
        valid = (pos + 1).clamp(max=WINDOW)
        col = torch.arange(WINDOW)
        keys = (pos + 1 - valid + col).clamp(max=end - 1)
        ids = BASE + (start % CHUNK + keys - start) % (2 * CHUNK)
        expected = torch.where(col < valid, ids, -1)
        assert torch.equal(ttnn.to_torch(window_rows).int(), expected), (start, length, s, t)


def test_build_two_bank_indices(device):
    """Hand-built windows exercise early compaction, empty top-k, the first full window and long tails."""
    valid = [1, 2, 126, 127, 128, 128]
    windows = torch.full((1, 1, len(valid), WINDOW), -1, dtype=torch.int32)
    for row, count in enumerate(valid):
        windows[0, 0, row, :count] = BASE + torch.arange(count)
    window_rows = _u32(device, windows)
    for k in (128, 8192):
        topk = torch.full((1, 1, len(valid), k), -1, dtype=torch.int32)
        expected = torch.full((1, 1, len(valid), WINDOW + k), -1, dtype=torch.int32)
        for row, (count, n) in enumerate(zip(valid, (1, 0, 126, 127, 3, k), strict=True)):
            topk[0, 0, row, :n] = torch.arange(n)
            expected[0, 0, row, :count] = windows[0, 0, row, :count]
            expected[0, 0, row, count : count + n] = topk[0, 0, row, :n]
        joint = ttnn.experimental.build_two_bank_indices(window_rows, _u32(device, topk))
        assert torch.equal(ttnn.to_torch(joint).int(), expected), k


def test_two_bank_index_rejects_invalid_inputs(device, expect_error):
    start = _u32(device, torch.zeros(1, 1, 1, 1))
    end = _u32(device, torch.ones(1, 1, 1, 1))
    offsets = _u32(device, torch.zeros(1, 1, 1, 2))
    with expect_error(RuntimeError, "Invalid query row count"):
        ttnn.experimental.prepare_two_bank_window(start, end, offsets, rows=0, chunk=CHUNK, local=LOCAL, base=BASE)
    windows = _u32(device, torch.ones(1, 1, 1, WINDOW))
    bound = _u32(device, torch.zeros(1, 1, 1, 1))
    for source in (start, bound):
        # A different buffer object can still share the input or the other output's address.
        alias = ttnn.view(ttnn.view(source, (1, 1)), source.shape)
        with expect_error(RuntimeError, "distinct buffers"):
            ttnn.experimental.prepare_two_bank_window(
                start, end, offsets, rows=1, chunk=CHUNK, local=LOCAL, base=BASE, output_tensors=(windows, bound, alias)
            )
    with expect_error(RuntimeError, "32-aligned k"):
        ttnn.experimental.build_two_bank_indices(windows, _u32(device, torch.zeros(1, 1, 1, 144)))
