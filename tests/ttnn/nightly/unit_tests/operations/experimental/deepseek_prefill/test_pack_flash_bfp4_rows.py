# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack

import pytest
import torch

import ttnn
from tt_py_test_utils_common.flash_bfp4_reference import (
    decode_rows,
    encode_rows,
)


def _values(rows):
    x = torch.randn(1, 1, rows, 512, generator=torch.Generator().manual_seed(rows)).bfloat16()
    # In units of 1/4, ties round to even. 1.875 would carry to the next exponent without saturation.
    x[..., :16] = torch.tensor(
        [0.0, -0.0, 0.125, -0.125, 0.375, -0.625, 0.875, -1.125, 1.375, -1.625, 1.875, -1.875, 1, -1, 1.75, -1.75]
    )
    x[..., 16:32] = 0
    x[..., 32:48] = x[..., :16] * (2.0**-121)
    x[..., 48:64] = x[..., :16] * (2.0**106)
    return x


def test_record_layout():
    x = _values(1)
    encoded = encode_rows(x)
    assert encoded[0, 0, 0, :4].tolist() == [127, 0, 6, 233]
    assert encoded[0, 0, 0, 64:72].tolist() == [0, 0, 0xA2, 0xC4, 0xE6, 0xF7, 0xC4, 0xF7]
    assert torch.equal(encode_rows(decode_rows(encoded)), encoded)


def _check(output, expected):
    assert output.dtype == ttnn.uint8 and output.layout == ttnn.ROW_MAJOR_LAYOUT
    assert output.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    assert tuple(output.shape) == tuple(expected.shape)
    actual = ttnn.to_torch(output).view(torch.uint8)
    assert torch.equal(actual, expected)
    assert torch.equal(decode_rows(actual), decode_rows(expected))


@pytest.mark.parametrize("rows", [1, 33, 241, 2560])
def test_pack_flash_bfp4_rows(device, rows):
    x = _values(rows)
    expected = encode_rows(x)
    # A second independent allocation and different values exercise cached address rebinding.
    first = ttnn.from_torch(x, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    second = ttnn.from_torch(-decode_rows(expected), device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    op = ttnn.experimental.deepseek_prefill.pack_flash_bfp4_rows
    y = op(first)
    entries = device.num_program_cache_entries()
    z = op(second)
    assert entries > 0 and device.num_program_cache_entries() == entries
    _check(y, expected)
    _check(z, encode_rows(-x))
    assert torch.equal(ttnn.to_torch(first), x)


@pytest.mark.parametrize("device_params", [dict(trace_region_size=1 << 20)], indirect=True)
def test_pack_flash_bfp4_rows_trace(device):
    x = _values(2560)
    expected = encode_rows(x)
    src = ttnn.from_torch(x, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    op = ttnn.experimental.deepseek_prefill.pack_flash_bfp4_rows
    _check(op(src), expected)
    with ExitStack() as cleanup:
        trace = ttnn.begin_trace_capture(device, cq_id=0)
        cleanup.callback(ttnn.release_trace, device, trace)
        try:
            out = op(src)
        finally:
            ttnn.end_trace_capture(device, trace, cq_id=0)
        for values in (-x, decode_rows(expected), x):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(values, layout=ttnn.ROW_MAJOR_LAYOUT), src)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            _check(out, encode_rows(values))


def test_pack_flash_bfp4_rows_rejects_invalid_inputs(device, expect_error):
    x = _values(32)
    op = ttnn.experimental.deepseek_prefill.pack_flash_bfp4_rows
    for invalid in (x[..., :128], x[0], x.reshape(1, 2, 16, 512)):
        with expect_error(RuntimeError, "1,1,n,512"):
            op(ttnn.from_torch(invalid, device=device, layout=ttnn.ROW_MAJOR_LAYOUT))
    for opts in (dict(layout=ttnn.TILE_LAYOUT), dict(dtype=ttnn.float32), dict(memory_config=ttnn.L1_MEMORY_CONFIG)):
        with expect_error(RuntimeError, "interleaved row-major BF16"):
            op(ttnn.from_torch(x, device=device, **opts))
