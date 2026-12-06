# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5: the call forms of ttnn's own unit tests that g6_zeros refused (ttnn_unit_test_refusals.md, run
r19, native fallback off), replayed against ttnn.zeros with the same positional and keyword arguments.

Each form calls ttnn.zeros and g6_zeros identically and compares what they return: shape, padded shape, dtype,
layout, storage, memory config, tensor topology, the values bit for bit, and the number of device programs each
launches (native fills on the device only for an interleaved TILE float32 / bfloat16 >= 128 KiB or bfloat8_b
tensor and writes every other form from the host; g6_zeros runs exactly one program for every non-empty device
form since Refinement 7).

Before Refinement 5 every form here raised in g6_zeros (TypeError for the positional dtype, UnsupportedAxisValue
for int32 / uint32 / uint16 / bfloat4_b, ValueError for rank 0 / rank > 4 / ttnn.Shape / L1 / sharded): the
public entry point only looked complete because it fell back to ttnn.zeros.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_zeros import g6_zeros

BF16, FP32, BF8, BF4 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b
I32, U32, U16 = ttnn.int32, ttnn.uint32, ttnn.uint16
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
DEV = "device"  # placeholder for the device fixture in a form's arguments


def _height_sharded(num_shards, shard_w):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, num_shards - 1))})
    spec = ttnn.ShardSpec(grid, [32, shard_w], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def _sharded(layout, buffer_type, grid_xy, shard_hw, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    if buffer_type == ttnn.BufferType.DRAM:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_xy[0] - 1, 0))})
    else:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_xy[0] - 1, grid_xy[1] - 1))})
    return ttnn.MemoryConfig(layout, buffer_type, ttnn.ShardSpec(grid, list(shard_hw), orientation))


HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
BL1, BDRAM = ttnn.BufferType.L1, ttnn.BufferType.DRAM
COL = ttnn.ShardOrientation.COL_MAJOR

# (id, args, kwargs, native programs). args[0] is the shape; DEV in args / kwargs becomes the device.
FORMS = [
    # TypeError (2 positional): test_prepare_conv_weights -> host tensors, positional dtype
    ("pos-dtype-host-weight", [torch.Size([64, 16, 4, 4]), BF16], {}, 0),
    ("pos-dtype-host-bias", [torch.Size([1, 1, 1, 640]), BF16], {}, 0),
    # int32: test_binary_backward_device_op (TILE, DRAM memory_config)
    ("int32-tile-dram", [(1, 1, 32, 32)], dict(dtype=I32, device=DEV, layout=TILE, memory_config=DRAM), 0),
    ("int32-tile-l1", [(1, 1, 32, 32)], dict(dtype=I32, device=DEV, layout=TILE, memory_config=L1), 0),
    ("int32-tile-large", [(1, 1, 1024, 128)], dict(dtype=I32, layout=TILE, device=DEV), 0),
    # uint32: test_argmax (ROW_MAJOR), test_sort index outputs
    ("uint32-rm-argmax", [[2, 1, 64, 64]], dict(dtype=U32, layout=RM, device=DEV), 0),
    ("uint32-tile", [[32, 64]], dict(dtype=U32, layout=TILE, device=DEV), 0),
    # uint16: test_sort
    ("uint16-rm", [[32, 64]], dict(dtype=U16, device=DEV, layout=RM), 0),
    ("uint16-tile-dram", [[64, 64]], dict(dtype=U16, device=DEV, layout=TILE, memory_config=DRAM), 0),
    # bfloat4_b: test_zeros_bfp4
    ("bf4b-32x32", [[32, 32]], dict(device=DEV, dtype=BF4, layout=TILE), 0),
    ("bf4b-5x96x64", [(5, 96, 64)], dict(device=DEV, dtype=BF4, layout=TILE), 0),
    # rank > 4: test_cumprod / test_cumsum failing cases (8 192 bf16 tiles: native fills on the device)
    ("rank9", [[1, 2, 3, 4, 5, 6, 7, 8, 9]], dict(dtype=BF16, layout=TILE, device=DEV), 1),
    ("rank9-last1", [[1, 2, 3, 4, 5, 6, 7, 8, 1]], dict(dtype=BF16, layout=TILE, device=DEV), 1),
    ("rank8", [[1, 2, 3, 4, 5, 6, 7, 8]], dict(dtype=BF16, layout=TILE, device=DEV), 1),
    # test_full bfloat8_b device fill: rank 0 and rank 5
    ("rank0-bf8b", [[]], dict(dtype=BF8, layout=TILE, device=DEV), 1),
    ("rank5-bf8b", [[2, 1, 3, 40, 70]], dict(dtype=BF8, layout=TILE, device=DEV), 1),
    ("rank0-bf16-tile", [[]], dict(dtype=BF16, layout=TILE, device=DEV), 0),
    # ttnn.Shape: test_binary_composite (situ_glu), 48 MiB bf16 -> device fill
    ("ttnn-shape-8192x3072", [ttnn.Shape([1, 1, 8192, 3072])], dict(dtype=BF16, layout=TILE, device=DEV), 1),
    # L1 interleaved: test_binary_composite; and an L1 form at the device-fill gate (our L1 program)
    ("l1-1x1x32x32", [torch.Size([1, 1, 32, 32])], dict(dtype=BF16, layout=TILE, device=DEV, memory_config=L1), 0),
    ("l1-tile-at-gate", [(1, 1, 512, 128)], dict(dtype=BF16, layout=TILE, device=DEV, memory_config=L1), 1),
    ("l1-bf8b", [(2, 64, 64)], dict(dtype=BF8, layout=TILE, device=DEV, memory_config=L1), 1),
    # height sharded: test_sort_preallocated_sharded_outputs
    ("hs-bf16", [[128, 32]], dict(dtype=BF16, device=DEV, layout=TILE, memory_config=_height_sharded(4, 32)), 0),
    ("hs-uint16", [[256, 64]], dict(dtype=U16, device=DEV, layout=TILE, memory_config=_height_sharded(8, 64)), 0),
    # Refinement 7: every sharded placement (native host-writes all of them; ours is one program)
    (
        "ws-l1-bf16",
        [[64, 256]],
        dict(dtype=BF16, device=DEV, layout=TILE, memory_config=_sharded(WS, BL1, (4, 1), (64, 64))),
        0,
    ),
    (
        "bs-l1-fp32",
        [[1, 2, 128, 128]],
        dict(dtype=FP32, device=DEV, layout=TILE, memory_config=_sharded(BS, BL1, (2, 4), (64, 64))),
        0,
    ),
    (
        "bs-l1-colmajor-ragged",
        [[100, 90]],
        dict(dtype=BF16, device=DEV, layout=TILE, memory_config=_sharded(BS, BL1, (2, 3), (64, 32), COL)),
        0,
    ),
    (
        "hs-l1-rm-uint32",
        [[64, 48]],
        dict(dtype=U32, device=DEV, layout=RM, memory_config=_sharded(HS, BL1, (1, 4), (16, 48))),
        0,
    ),
    (
        "ws-l1-rm-bf16",
        [[8, 128]],
        dict(dtype=BF16, device=DEV, layout=RM, memory_config=_sharded(WS, BL1, (4, 1), (8, 32))),
        0,
    ),
    (
        "hs-dram-bf16",
        [[256, 64]],
        dict(dtype=BF16, device=DEV, layout=TILE, memory_config=_sharded(HS, BDRAM, (4, 1), (64, 64))),
        0,
    ),
    (
        "ws-dram-bf8b",
        [[64, 512]],
        dict(dtype=BF8, device=DEV, layout=TILE, memory_config=_sharded(WS, BDRAM, (8, 1), (64, 64))),
        0,
    ),
    (
        "hs-l1-many-shards",
        [[4096, 64]],
        dict(dtype=BF16, device=DEV, layout=TILE, memory_config=_sharded(HS, BL1, (8, 8), (64, 64))),
        0,
    ),
    # integer / bf4 / RM in L1 interleaved (native host write; ours one program)
    ("uint8-rm-l1", [[3, 5, 7]], dict(dtype=ttnn.uint8, device=DEV, layout=RM, memory_config=L1), 0),
    ("int8-tile", [[2, 40, 70]], dict(dtype=ttnn.int8, device=DEV, layout=TILE), 0) if hasattr(ttnn, "int8") else None,
    ("bf4b-l1", [[2, 64, 96]], dict(device=DEV, dtype=BF4, layout=TILE, memory_config=L1), 0),
    # defaults: test_zeros (bfloat16, ROW_MAJOR, DRAM)
    ("defaults-32x32", [[32, 32]], dict(device=DEV), 0),
    ("defaults-5x96x64", [[5, 96, 64]], dict(device=DEV), 0),
    # zero volume: test_zeros_tile_zero_volume
    ("empty-bf8b", [[1, 0, 32, 32]], dict(dtype=BF8, layout=TILE, device=DEV), 0),
]


def _bind(seq, device):
    return [device if a is DEV else a for a in seq]


def _bind_kw(kw, device):
    return {k: (device if v is DEV else v) for k, v in kw.items()}


def _bits(t):
    t = ttnn.to_torch(t)
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    return t


def _programs(device, fn):
    on_device = device is not None
    if on_device:
        device.enable_program_cache()
        device.clear_program_cache()
    out = fn()
    return out, (device.num_program_cache_entries() if on_device else 0)


FORMS = [f for f in FORMS if f is not None]


@pytest.mark.parametrize("args, kwargs, programs", [pytest.param(*f[1:], id=f[0]) for f in FORMS])
def test_g6_zeros_ttnn_call(device, args, kwargs, programs):
    a, kw = _bind(args, device), _bind_kw(kwargs, device)
    dev = device if any(x is DEV for x in list(args) + list(kwargs.values())) else None
    ref, ref_programs = _programs(dev, lambda: ttnn.zeros(*a, **kw))
    ours, our_programs = _programs(dev, lambda: g6_zeros(*a, **kw))

    assert ref_programs == programs, f"native launched {ref_programs} programs (form expects {programs})"
    # Refinement 7: g6_zeros writes every device output with its own program (one per call), the forms native
    # writes from the host included; zero volume and host tensors launch none.
    expect_ours = 1 if dev is not None and ttnn.is_tensor_storage_on_device(ref) and ref.volume() else 0
    assert our_programs == expect_ours, f"g6_zeros launched {our_programs} programs (expects {expect_ours})"
    assert ours.shape == ref.shape
    assert ours.padded_shape == ref.padded_shape
    assert ours.dtype == ref.dtype
    assert ours.layout == ref.layout
    assert ours.storage_type() == ref.storage_type()
    assert str(ours.tensor_topology()) == str(ref.tensor_topology())
    if ttnn.is_tensor_storage_on_device(ref):
        assert ours.memory_config() == ref.memory_config()
    a_bits, r_bits = _bits(ours), _bits(ref)
    assert a_bits.shape == r_bits.shape
    if a_bits.numel():
        assert bool((a_bits == r_bits).all()), "values differ from native"
        assert bool((a_bits == 0).all()), "not all +0.0"


@pytest.mark.parametrize(
    "shape, dtype",
    [pytest.param((1, 1, 512, 128), BF16, id="l1_bf16"), pytest.param((2, 64, 64), BF8, id="l1_bf8b")],
)
def test_g6_zeros_l1_dirty_destination(device, shape, dtype):
    """The L1-interleaved device fill lands on a freed L1 range that held 1.0 everywhere and comes out all zero."""
    ttnn.deallocate(g6_zeros(list(shape), dtype=dtype, layout=TILE, device=device, memory_config=L1))
    dirty = ttnn.from_torch(
        torch.ones(shape, dtype=torch.bfloat16), dtype=dtype, layout=TILE, device=device, memory_config=L1
    )
    address = dirty.buffer_address()
    ttnn.deallocate(dirty)
    out = g6_zeros(list(shape), dtype=dtype, layout=TILE, device=device, memory_config=L1)
    assert out.buffer_address() == address, "output did not reuse the poisoned range; case is vacuous"
    assert int((ttnn.to_torch(out).float().view(torch.int32) != 0).sum().item()) == 0


_DIRTY_FORMS = [
    "int32-tile-dram",
    "uint32-rm-argmax",
    "bf4b-5x96x64",
    "uint8-rm-l1",
    "defaults-5x96x64",
    "rank0-bf16-tile",
    "hs-bf16",
    "ws-l1-bf16",
    "bs-l1-fp32",
    "bs-l1-colmajor-ragged",
    "hs-l1-rm-uint32",
    "ws-l1-rm-bf16",
    "hs-dram-bf16",
    "ws-dram-bf8b",
    "hs-l1-many-shards",
]


@pytest.mark.parametrize("args, kwargs", [pytest.param(f[1], f[2], id=f[0]) for f in FORMS if f[0] in _DIRTY_FORMS])
def test_g6_zeros_dirty_destination_every_placement(device, args, kwargs):
    """Refinement 7: the device-written forms (formerly native's host path; sharded included) land on a freed
    range that held 1 everywhere (padding included) and come out all zero."""
    kw = _bind_kw(kwargs, device)
    shape = list(args[0])
    ttnn.deallocate(g6_zeros(shape, **kw))  # builds the program first
    dtype, layout = kw.get("dtype", BF16), kw.get("layout", RM)
    tdt = torch.int32 if dtype in (I32, U32, U16, ttnn.uint8) else torch.float32
    dirty = ttnn.from_torch(
        torch.ones(shape, dtype=tdt),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=kw.get("memory_config", DRAM),
    )
    address = dirty.buffer_address()
    ttnn.deallocate(dirty)
    out = g6_zeros(shape, **kw)
    assert out.buffer_address() == address, "output did not reuse the poisoned range; case is vacuous"
    assert int((ttnn.to_torch(out).float() != 0).sum().item()) == 0
