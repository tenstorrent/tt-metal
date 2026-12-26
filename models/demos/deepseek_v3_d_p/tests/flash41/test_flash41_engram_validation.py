# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Reject invalid inputs before building a distributed lookup program."""

from contextlib import ExitStack

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram import PAGE_WORDS

pytestmark = pytest.mark.use_module_device


def _tensor(device, shape, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, **kwargs):
    spec = ttnn.TensorSpec(shape, dtype, layout, **kwargs)
    return ttnn.allocate_tensor_on_device(spec, device)


@pytest.mark.parametrize(
    "case,message",
    [
        ("alias", "Engram upload buffers must be distinct"),
        ("offset", "Engram upload exceeds table capacity"),
        ("offset-wrap", "Engram upload exceeds table capacity"),
        ("rank", "Expected rank-four nonempty table"),
        ("dtype", "Expected unpadded"),
        ("l1", "Expected unpadded"),
        ("layout", "Expected unpadded"),
        ("other-mesh", "Engram buffers must be allocated on the same mesh"),
        ("shape", "Expected unpadded"),
        ("host", "Engram buffers must be allocated on the same mesh"),
    ],
)
def test_engram_upload_rejects_invalid_pages(device, expect_error, case, message):
    shape = [1, 1, 1, PAGE_WORDS]
    src = _tensor(device, shape, ttnn.int32)
    dest = _tensor(device, shape, ttnn.int32)
    offset = 0
    if case == "alias":
        dest = src
    elif case in ("offset", "offset-wrap"):
        offset = 1 if case == "offset" else 2**32 - 1
    elif case == "rank":
        src = _tensor(device, shape[1:], ttnn.int32)
    elif case == "dtype":
        src = _tensor(device, shape, ttnn.uint32)
    elif case == "l1":
        src = _tensor(device, shape, ttnn.int32, memory_config=ttnn.L1_MEMORY_CONFIG)
    elif case == "layout":
        src = _tensor(device, shape, ttnn.int32, ttnn.TILE_LAYOUT)
    elif case == "other-mesh":
        device.quiesce_devices()
        with ExitStack() as cleanup:
            child = device.create_submesh(ttnn.MeshShape(1, 1))
            cleanup.callback(ttnn.close_mesh_device, child)
            # Parent quiesce also visits the live child. Run it after the rejected
            # operation and before closing that child's subdevice manager.
            cleanup.callback(device.quiesce_devices)
            other = _tensor(child, shape, ttnn.int32)
            cleanup.callback(ttnn.deallocate, other)
            with expect_error(RuntimeError, message):
                ttnn.experimental.deepseek_prefill.upload_engram_table(src, other, 0)
        return
    elif case == "shape":
        src = _tensor(device, [1, 1, 1, 16], ttnn.int32)
    elif case == "host":
        dest = ttnn.from_torch(torch.zeros(shape, dtype=torch.int32), dtype=ttnn.int32)
    with expect_error(RuntimeError, message):
        ttnn.experimental.deepseek_prefill.upload_engram_table(src, dest, offset)


@pytest.mark.parametrize(
    "case,message",
    [
        ("vocab", "Invalid Engram hash parameters"),
        ("primes", "Invalid Engram hash parameters"),
        ("multipliers", "Invalid Engram hash parameters"),
        ("ids", "Expected unpadded"),
        ("tail", "Expected unpadded"),
        ("map", "Expected unpadded"),
        ("table", "Engram tables must be allocated on the same mesh"),
        ("output", "Expected unpadded"),
        ("aliased-outs", "Engram outputs must be distinct"),
        ("short-tile", "Engram outputs require standard non-transposed 32x32 tiles"),
        ("transposed", "Engram outputs require standard non-transposed 32x32 tiles"),
        ("mesh", "Engram requires an 8x4 mesh"),
    ],
)
def test_engram_lookup_rejects_invalid_inputs(device, expect_error, case, message):
    ids = _tensor(device, [1, 160], ttnn.uint32)
    tail = _tensor(device, [1, 16], ttnn.uint32)
    token_map = _tensor(device, [1, 1, 1, 16], ttnn.int32)
    table = _tensor(device, [1, 1, 1, PAGE_WORDS], ttnn.int32)
    shape = [1, 1, 160, 6144]
    out = _tensor(device, shape, ttnn.bfloat8_b, ttnn.TILE_LAYOUT)
    other = _tensor(device, shape, ttnn.bfloat8_b, ttnn.TILE_LAYOUT)
    vocab, primes, multipliers = 16, [257] * 48, [3] * 8
    if case == "vocab":
        vocab = 0
    elif case == "primes":
        primes.pop()
    elif case == "multipliers":
        multipliers.pop()
    elif case == "ids":
        ids = tail
    elif case == "tail":
        tail = ids
    elif case == "map":
        token_map = tail
    elif case == "table":
        table = ttnn.from_torch(torch.zeros(1, 1, 1, PAGE_WORDS, dtype=torch.int32), dtype=ttnn.int32)
    elif case == "output":
        other = tail
    elif case == "aliased-outs":
        other = out
    elif case in ("short-tile", "transposed"):
        tile = ttnn.Tile([16, 32]) if case == "short-tile" else ttnn.Tile([32, 32], transpose_tile=True)
        other = _tensor(device, shape, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, tile=tile)
    with expect_error(RuntimeError, message):
        ttnn.experimental.deepseek_prefill.engram_lookup(
            ids, tail, token_map, table, table, out, other, vocab, 2, primes, multipliers
        )
