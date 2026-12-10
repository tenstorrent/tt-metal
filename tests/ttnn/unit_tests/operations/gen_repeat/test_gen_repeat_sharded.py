# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2: gen_repeat on sharded inputs and sharded output memory configs.

Replays the sharded call forms of ttnn's nightly tests (test_universal_input_tm_repeat.py,
test_repeat_codegen_routing.py) and compares gen_repeat with ttnn.repeat on the same input:
values (bit-exact), shape, padded shape and the output memory config (incl. the shard spec ttnn
derives for a spec-less sharded memory_config).
"""

import pytest
import torch

import ttnn
from ttnn.operations.gen_repeat import gen_repeat

TL, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
WS = ttnn.TensorMemoryLayout.WIDTH_SHARDED
BS = ttnn.TensorMemoryLayout.BLOCK_SHARDED
ROW = ttnn.ShardOrientation.ROW_MAJOR
COL = ttnn.ShardOrientation.COL_MAJOR
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _ru(x, m):
    return -(-x // m) * m


def _hw(shape, layout):
    h = 1
    for d in shape[:-1]:
        h *= d
    w = shape[-1]
    if layout == TL:
        h = (h // shape[-2]) * _ru(shape[-2], 32)
        w = _ru(w, 32)
    return h, w


def _grid(device):
    return device.compute_with_storage_grid_size()


def height(shape, layout=TL, n=4, orientation=ROW, buffer_type=ttnn.BufferType.L1):
    def make(device):
        h, w = _hw(shape, layout)
        sh = -(-h // n)
        if layout == TL:
            sh = _ru(sh, 32)
        cores = ttnn.num_cores_to_corerangeset(n, _grid(device), True)
        return ttnn.MemoryConfig(HS, buffer_type, ttnn.ShardSpec(cores, (sh, w), orientation))

    return make


def width(shape, layout=TL, n=4):
    def make(device):
        h, w = _hw(shape, layout)
        sw = -(-w // n)
        if layout == TL:
            sw = _ru(sw, 32)
        cores = ttnn.num_cores_to_corerangeset(n, _grid(device), True)
        return ttnn.MemoryConfig(WS, ttnn.BufferType.L1, ttnn.ShardSpec(cores, (h, sw), ROW))

    return make


def block(shape, layout=TL, gx=2, gy=2, orientation=ROW, shard=None):
    def make(device):
        h, w = _hw(shape, layout)
        sh, sw = shard if shard else (-(-h // gy), -(-w // gx))
        if layout == TL:
            sh, sw = _ru(sh, 32), _ru(sw, 32)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
        return ttnn.MemoryConfig(BS, ttnn.BufferType.L1, ttnn.ShardSpec(cores, (sh, sw), orientation))

    return make


def explicit(memory_layout, n, shard):
    def make(device):
        cores = ttnn.num_cores_to_corerangeset(n, _grid(device), True)
        return ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, ttnn.ShardSpec(cores, shard, ROW))

    return make


def nd(shard_shape, n=2, buffer_type=ttnn.BufferType.L1):
    def make(device):
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n - 1, 0))])
        return ttnn.MemoryConfig(buffer_type, ttnn.NdShardSpec(ttnn.Shape(shard_shape), grid))

    return make


def specless(memory_layout):
    return lambda device: ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1)


def fixed(mc):
    return lambda device: mc


# (id, shape, reps, layout, input placement, memory_config (None: none passed), dtype)
CASES = [
    # native TILE sharded paths
    ("tile_height_last_dim", (1, 1, 128, 64), (1, 1, 1, 2), TL, height((1, 1, 128, 64)), fixed(L1)),
    ("tile_width_upper_dim", (1, 1, 64, 128), (2, 1, 1, 1), TL, width((1, 1, 64, 128)), fixed(L1)),
    ("tile_block_h_dim", (1, 1, 64, 64), (1, 1, 2, 1), TL, block((1, 1, 64, 64)), fixed(L1)),
    ("tile_height_to_height", (1, 1, 128, 64), (1, 1, 1, 2), TL, height((1, 1, 128, 64)), height((1, 1, 128, 128))),
    ("tile_multi_dim", (1, 1, 64, 64), (2, 1, 2, 1), TL, block((1, 1, 64, 64)), fixed(L1)),
    # ROW_MAJOR sharded inputs (width / block cut a row into several pages)
    ("rm_height_last_dim", (4, 32), (1, 2), RM, height((1, 1, 4, 32), RM), fixed(L1)),
    ("rm_height_upper_dim", (4, 32), (2, 1), RM, height((1, 1, 4, 32), RM), fixed(L1)),
    ("rm_block_last_dim", (4, 64), (1, 2), RM, block((1, 1, 4, 64), RM), fixed(L1)),
    ("rm_width_last_dim", (4, 64), (1, 2), RM, width((1, 1, 4, 64), RM), fixed(L1)),
    ("rm_block_upper_dim", (4, 64), (2, 1), RM, block((1, 1, 4, 64), RM), fixed(L1)),
    ("rm_block_to_block", (1, 1, 4, 64), (1, 1, 1, 2), RM, block((1, 1, 4, 64), RM), specless(BS)),
    ("rm_width_to_width", (1, 1, 4, 64), (1, 1, 1, 2), RM, width((1, 1, 4, 64), RM), specless(WS)),
    ("rm_width_ld56", (1, 1, 4, 56), (1, 1, 1, 3), RM, explicit(WS, 2, (4, 28)), specless(WS)),
    ("rm_width_ld24", (1, 1, 4, 24), (1, 1, 1, 6), RM, explicit(WS, 2, (4, 12)), specless(WS)),
    ("rm_width_upper_f32", (1, 2, 64, 128), (2, 2, 1, 1), RM, width((1, 2, 64, 128), RM), width((2, 4, 64, 128), RM)),
    # spec-less sharded outputs and the default (None) placement of a sharded x
    ("tile_width_to_width_nospec", (1, 1, 64, 128), (1, 1, 1, 2), TL, width((1, 1, 64, 128)), specless(WS)),
    ("rm_height_to_height_nospec", (1, 1, 128, 64), (1, 1, 1, 2), RM, height((1, 1, 128, 64), RM), specless(HS)),
    ("tile_subtile_height", (1, 1, 64, 32), (1, 1, 1, 2), TL, explicit(HS, 2, (32, 32)), specless(HS)),
    ("i2s_tile_H", (1, 1, 64, 64), (1, 1, 1, 2), TL, fixed(L1), specless(HS)),
    ("i2s_tile_W", (1, 1, 64, 64), (1, 1, 1, 2), TL, fixed(L1), specless(WS)),
    ("i2s_tile_B", (1, 1, 64, 64), (1, 1, 1, 2), TL, fixed(L1), specless(BS)),
    ("i2s_rm_B", (1, 1, 64, 128), (1, 1, 1, 2), RM, fixed(L1), specless(BS)),
    ("i2s_rm_W", (1, 1, 64, 128), (1, 1, 1, 2), RM, fixed(L1), specless(WS)),
    ("i2s_rm_B_C", (1, 4, 32, 64), (1, 2, 1, 1), RM, fixed(L1), specless(BS)),
    ("i2s_rm_H", (1, 1, 32, 32), (1, 1, 2, 1), RM, fixed(L1), specless(HS)),
    ("i2s_rm_B_tile_fallback", (1, 1, 224, 112), (1, 1, 1, 2), RM, fixed(L1), specless(BS)),
    ("i2s_shrink_B", (1, 1, 32, 32), (1, 1, 2, 2), TL, fixed(L1), specless(BS)),
    ("height_default", (1, 1, 128, 64), (1, 1, 1, 2), TL, height((1, 1, 128, 64)), None),
    ("width_default", (1, 1, 64, 128), (1, 1, 1, 2), TL, width((1, 1, 64, 128)), None),
    ("block_default", (1, 1, 64, 64), (1, 1, 1, 2), TL, block((1, 1, 64, 64)), None),
    ("rank5_height", (2, 1, 1, 64, 64), (1, 1, 1, 1, 2), TL, height((2, 1, 1, 64, 64)), None),
    ("block_irregular_h", (1, 1, 65, 64), (1, 1, 1, 2), TL, block((1, 1, 65, 64), gx=2, gy=3, shard=(32, 32)), None),
    ("block_uneven_h96", (1, 1, 96, 64), (1, 1, 1, 2), TL, block((1, 1, 96, 64), shard=(64, 32)), None),
    ("height_C_3cores", (1, 3, 32, 32), (1, 2, 1, 1), TL, explicit(HS, 3, (32, 32)), fixed(L1)),
    ("block_to_height_nospec", (1, 1, 96, 64), (1, 1, 1, 2), TL, block((1, 1, 96, 64), shard=(64, 32)), specless(HS)),
    ("col_block_to_block", (1, 1, 64, 64), (1, 1, 1, 2), TL, block((1, 1, 64, 64), orientation=COL), specless(BS)),
    ("col_block_to_height", (1, 1, 64, 64), (1, 1, 1, 2), TL, block((1, 1, 64, 64), orientation=COL), specless(HS)),
    (
        "col_height_to_height",
        (1, 1, 128, 128),
        (1, 1, 1, 2),
        TL,
        height((1, 1, 128, 128), orientation=COL),
        specless(HS),
    ),
    ("width_to_height", (1, 1, 64, 128), (1, 1, 1, 2), TL, width((1, 1, 64, 128)), height((1, 1, 64, 256))),
    ("mismatched_grids", (1, 1, 128, 64), (1, 1, 1, 2), TL, explicit(HS, 4, (32, 64)), explicit(HS, 2, (64, 128))),
    (
        "dram_height_sharded",
        (1, 1, 128, 64),
        (1, 1, 1, 2),
        TL,
        height((1, 1, 128, 64), buffer_type=ttnn.BufferType.DRAM),
        fixed(L1),
    ),
    ("hotspot_height_x8", (1, 2, 256, 128), (2, 1, 1, 1), TL, height((1, 2, 256, 128), n=8), fixed(L1)),
    ("hotspot_height_dram", (1, 2, 256, 128), (2, 1, 1, 1), TL, height((1, 2, 256, 128), n=4), fixed(DRAM)),
    # ND sharded outputs (and an ND input)
    ("i2nd_last_dim", (1, 1, 64, 64), (1, 1, 1, 2), TL, fixed(L1), nd((1, 1, 64, 64))),
    ("i2nd_height", (1, 1, 64, 64), (1, 1, 2, 1), TL, fixed(L1), nd((1, 1, 64, 64))),
    ("nd2nd_last_dim", (1, 1, 64, 64), (1, 1, 1, 2), TL, nd((1, 1, 32, 64)), nd((1, 1, 64, 64))),
    ("i2nd_round_robin", (1, 2, 64, 64), (1, 2, 1, 1), TL, fixed(L1), nd((1, 1, 32, 64), n=4)),
    ("rm_i2nd", (1, 1, 64, 64), (1, 1, 1, 2), RM, fixed(L1), nd((1, 1, 16, 128), n=4)),
    ("i2nd_dram", (1, 1, 64, 64), (1, 1, 2, 1), TL, fixed(L1), nd((1, 1, 64, 64), buffer_type=ttnn.BufferType.DRAM)),
    # all-ones reps: same buffer, a view, or a copy into another placement
    ("ones_height", (1, 1, 64, 64), (1, 1, 1, 1), TL, height((1, 1, 64, 64)), None),
    ("ones_height_to_width", (1, 1, 64, 64), (1, 1, 1, 1), TL, height((1, 1, 64, 64)), specless(WS)),
    ("ones_rank_expand", (1, 64, 64), (1, 1, 1, 1), TL, height((1, 1, 64, 64)), None),
    ("ones_nd_to_nd", (1, 1, 64, 64), (1, 1, 1, 1), TL, nd((1, 1, 32, 64)), nd((1, 1, 64, 32))),
]


def _summary(t):
    return (tuple(t.shape), tuple(t.padded_shape), t.dtype, t.layout, str(t.memory_config()))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_sharded_matches_ttnn_repeat(device, case, dtype):
    name, shape, reps, layout, in_mc, out_mc = case
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.float32).to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)
    xt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=in_mc(device))
    kwargs = {} if out_mc is None else {"memory_config": out_mc(device)}
    stock = ttnn.repeat(xt, list(reps), **kwargs)
    ours = gen_repeat(xt, list(reps), **kwargs)
    assert _summary(ours) == _summary(stock)
    assert (ours.buffer_address() == xt.buffer_address()) == (stock.buffer_address() == xt.buffer_address())
    expected = x.repeat(*([1] * (x.dim() - len(reps)) + list(reps)))
    assert torch.equal(ttnn.to_torch(ours.cpu().to(RM)), expected)


@pytest.mark.parametrize("shard_shape", [(1, 1, 64, 32), (1, 1, 32, 64)], ids=["fits_2d", "round_robin"])
@pytest.mark.parametrize("source", [None, "nd_config", "tensor"])
def test_sharded_preallocated_output(device, shard_shape, source):
    shape, reps = ((1, 1, 64, 64), (1, 1, 1, 2)) if shard_shape == (1, 1, 64, 32) else ((1, 2, 64, 64), (1, 2, 1, 1))
    x = torch.rand(shape, dtype=torch.bfloat16)
    expected = x.repeat(*reps)
    mc = nd(shard_shape, n=4)(device)
    xt = ttnn.from_torch(x, layout=TL, device=device, memory_config=L1)
    out = ttnn.from_torch(torch.zeros(expected.shape, dtype=torch.bfloat16), layout=TL, device=device, memory_config=mc)
    request = {None: None, "nd_config": mc, "tensor": out.memory_config()}[source]
    result = gen_repeat(xt, list(reps), memory_config=request, optional_output_tensor=out)
    assert result.buffer_address() == out.buffer_address()
    assert result.memory_config().nd_shard_spec == mc.nd_shard_spec
    assert torch.equal(ttnn.to_torch(out), expected)


def test_preallocated_mismatches_raise(device, expect_error):
    x = ttnn.from_torch(torch.rand((1, 1, 64, 64), dtype=torch.bfloat16), layout=TL, device=device, memory_config=L1)
    out_shape = (1, 1, 64, 128)
    prealloc = ttnn.empty(out_shape, ttnn.bfloat16, TL, device, height(out_shape, n=2)(device))
    with expect_error(RuntimeError, "shard_spec must match"):
        gen_repeat(x, [1, 1, 1, 2], memory_config=height(out_shape, n=4)(device), optional_output_tensor=prealloc)
    lockstep = nd((1, 1, 64, 32), n=4)(device)
    lockstep.experimental_set_range_lockstep_allocation(True)
    out = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.bfloat16), layout=TL, device=device, memory_config=lockstep
    )
    with expect_error(RuntimeError, "allocation mode must match"):
        gen_repeat(x, [1, 1, 1, 2], memory_config=nd((1, 1, 64, 32), n=4)(device), optional_output_tensor=out)
    with expect_error(RuntimeError, "must not alias the input buffer"):
        gen_repeat(x, [1, 1, 1, 1], optional_output_tensor=x)


def test_sharded_zero_rep(device):
    x = ttnn.from_torch(
        torch.rand((1, 1, 64, 64), dtype=torch.bfloat16),
        layout=TL,
        device=device,
        memory_config=height((1, 1, 64, 64))(device),
    )
    out = gen_repeat(x, [1, 0, 1, 1])
    assert tuple(out.shape) == (1, 0, 64, 64)
