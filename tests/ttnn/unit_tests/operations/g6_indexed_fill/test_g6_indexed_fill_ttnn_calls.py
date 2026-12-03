# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Every call form ttnn's own unit tests make to ttnn.indexed_fill (ttnn_unit_test_refusals.md:
tests/ttnn/unit_tests/operations/data_movement/test_indexed_fill.py, plus the tt_eager and docs
example calls), replayed on g6_indexed_fill and on ttnn.indexed_fill with the same inputs.

g6_indexed_fill must answer each one itself and return what ttnn returns: values (bit-exact: values
are moved, never computed), shape, padded shape, dtype, layout and memory config. ttnn.indexed_fill
is called here only as the reference.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_indexed_fill import g6_indexed_fill
import ttnn.operations.g6_indexed_fill.g6_indexed_fill as g6_module

L1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
DRAM = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def _ids(device, B, b, dtype=torch.int64):
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    return ttnn.Tensor(batch_id, ttnn.uint32).to(device, L1)


def _t(device, shape, layout, memory_config=None, dtype=ttnn.bfloat16):
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    kwargs = {} if memory_config is None else {"memory_config": memory_config}
    return ttnn.from_torch(torch.rand(shape, dtype=torch_dtype), dtype=dtype, layout=layout, device=device, **kwargs)


def _grid(x, y):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))])


def _sharded(shape, strategy, y, x, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.create_sharded_memory_config(
        shape=shape, core_grid=ttnn.CoreGrid(y=y, x=x), strategy=strategy, orientation=orientation
    )


H_, W_, B_ = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK


# Each case: device -> (batch_ids, input_a, input_b, kwargs)
def _tile_layout(sa, sb):
    return lambda d: (_ids(d, sa[0], sb[0]), _t(d, sa, TILE), _t(d, sb, TILE), {})


def _mixed(d):
    B, b, H, D = 8, 3, 36, 8
    ids = ttnn.Tensor(torch.randperm(B)[:b].reshape(1, 1, 1, b), ttnn.uint32).to(d, L1)
    return ids, _t(d, (B, 1, H, D), RM, L1), _t(d, (b, 1, H, D), RM, DRAM), {"memory_config": L1}


def _height_sharded(B, b, D):
    def make(d):
        mc = _sharded((B, 1, 1, D), H_, 1, B)
        return _ids(d, B, b), _t(d, (B, 1, 1, D), RM, mc), _t(d, (b, 1, 1, D), RM, L1), {"memory_config": mc}

    return make


def _sharded_out(strategy, layout, B, H, W, b, gy, gx, orientation=ttnn.ShardOrientation.ROW_MAJOR, b_sharded=False):
    def make(d):
        mc = _sharded((B, 1, H, W), strategy, gy, gx, orientation)
        b_mc = (
            _sharded(
                (b, 1, H, W), strategy, gy, gx, orientation if b_sharded == "col" else ttnn.ShardOrientation.ROW_MAJOR
            )
            if b_sharded
            else L1
        )
        if b_sharded == "col":
            b_mc = _sharded((b, 1, H, W), strategy, gy, gx, ttnn.ShardOrientation.COL_MAJOR)
            mc = _sharded((B, 1, H, W), strategy, gy, gx)
        return _ids(d, B, b), _t(d, (B, 1, H, W), layout, mc), _t(d, (b, 1, H, W), layout, b_mc), {"memory_config": mc}

    return make


def _width_col_major(B, H, W, b, gy, gx):
    def make(d):
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_grid(gx, gy), (B * H, W // (gx * gy)), ttnn.ShardOrientation.COL_MAJOR),
        )
        return _ids(d, B, b), _t(d, (B, 1, H, W), TILE, mc), _t(d, (b, 1, H, W), TILE, L1), {"memory_config": mc}

    return make


def _height_col_major(B, gy, gx):
    def make(d):
        D, b = 32, 2
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_grid(gx, gy), (1, D), ttnn.ShardOrientation.COL_MAJOR),
        )
        return _ids(d, B, b), _t(d, (B, 1, 1, D), RM, mc), _t(d, (b, 1, 1, D), RM, L1), {"memory_config": mc}

    return make


def _sharded_in_interleaved_out(strategy, gy, gx, B=4, H=64, W=128, b=2):
    def make(d):
        mc = _sharded((B, 1, H, W), strategy, gy, gx)
        return _ids(d, B, b), _t(d, (B, 1, H, W), TILE, mc), _t(d, (b, 1, H, W), TILE, L1), {"memory_config": L1}

    return make


def _dram_sharded(B, b, D):
    def make(d):
        g = d.dram_grid_size()
        n = min(B, g.x * g.y)
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(_grid(n, 1), (-(-B // n), D), ttnn.ShardOrientation.ROW_MAJOR),
        )
        return _ids(d, B, b), _t(d, (B, 1, 1, D), RM, mc), _t(d, (b, 1, 1, D), RM, L1), {"memory_config": mc}

    return make


def _nd_sharded(B, H, W, b):
    def make(d):
        g = d.compute_with_storage_grid_size()
        mc = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([1, 1, H, W]), _grid(g.x, g.y)))
        return _ids(d, B, b), _t(d, (B, 1, H, W), RM, mc), _t(d, (b, 1, H, W), RM, L1), {"memory_config": L1}

    return make


def _dim(shape_a, b, dim, layout):
    def make(d):
        shape_b = list(shape_a)
        shape_b[dim] = b
        return _ids(d, shape_a[dim], b), _t(d, shape_a, layout), _t(d, tuple(shape_b), layout), {"dim": dim}

    return make


def _nd_output(dim):
    def make(d):
        shape_a, b = (8, 1, 64, 64), 3
        shape_b = list(shape_a)
        shape_b[dim] = b
        spec = ttnn.TensorSpec(
            shape=shape_a,
            dtype=ttnn.bfloat16,
            layout=TILE,
            nd_shard_spec=ttnn.NdShardSpec(
                shard_shape=ttnn.Shape([1, 1, 32, 32]), grid=_grid(3, 4), orientation=ttnn.ShardOrientation.ROW_MAJOR
            ),
            buffer_type=ttnn.BufferType.L1,
        )
        a = ttnn.from_torch(torch.rand(shape_a, dtype=torch.bfloat16), spec=spec, device=d)
        return _ids(d, shape_a[dim], b), a, _t(d, tuple(shape_b), TILE), {"dim": dim}

    return make


def _specless(layout_kind):
    def make(d):
        shape = (2, 1, 32, 64)
        out = ttnn.MemoryConfig(layout_kind, ttnn.BufferType.L1)
        return _ids(d, 2, 1), _t(d, shape, TILE, L1), _t(d, (1,) + shape[1:], TILE, L1), {"memory_config": out}

    return make


def _program_cache(sharded):
    def make(d):
        B, b, D = 8, 3, 32
        if sharded:
            mc = _sharded((B, 1, 1, D), H_, 1, B)
            return _ids(d, B, b), _t(d, (B, 1, 1, D), RM, mc), _t(d, (b, 1, 1, D), RM, L1), {"memory_config": mc}
        return _ids(d, B, b), _t(d, (B, 1, 1, D), TILE), _t(d, (b, 1, 1, D), TILE), {}

    return make


def _tt_eager(B, b, D):
    def make(d):
        ids = ttnn.Tensor(torch.randint(0, B - 1, (1, 1, 1, b)), ttnn.uint32).to(d, L1)
        a = ttnn.Tensor(torch.rand((B, 1, 1, D), dtype=torch.bfloat16), ttnn.bfloat16).to(d)
        v = ttnn.Tensor(torch.rand((b, 1, 1, D), dtype=torch.bfloat16), ttnn.bfloat16).to(d)
        return ids, a, v, {}

    return make


CASES = {
    **{
        f"tile_layout-{sa}": _tile_layout(sa, sb)
        for sa, sb in [
            ((32, 1, 20, 24), (6, 1, 20, 24)),
            ((29, 1, 32, 56), (14, 1, 32, 56)),
            ((22, 1, 55, 29), (17, 1, 55, 29)),
            ((25, 1, 67, 83), (14, 1, 67, 83)),
            ((17, 1, 10, 12), (18, 1, 10, 12)),
        ]
    },
    "row_major_mixed_buffer_types": _mixed,
    **{
        f"height_sharded-B{B}-b{b}-D{D}": _height_sharded(B, b, D)
        for B, b, D in [(8, 3, 64), (4, 2, 32), (6, 4, 128), (2, 1, 64)]
    },
    **{
        f"block_sharded_tile-{p}": _sharded_out(B_, TILE, *p)
        for p in [(4, 64, 64, 2, 2, 2), (8, 64, 128, 3, 2, 4), (4, 128, 64, 1, 2, 2), (4, 64, 128, 2, 2, 2)]
    },
    **{
        f"width_sharded-{lay}-{p}": _sharded_out(W_, layout, *p)
        for p in [(4, 64, 128, 2, 2, 2), (8, 64, 256, 3, 2, 4), (4, 128, 128, 1, 2, 2), (4, 64, 256, 2, 2, 2)]
        for lay, layout in [("tile", TILE), ("rm", RM)]
    },
    **{
        f"rm_width_sharded_input_b-{p}": _sharded_out(W_, RM, *p, b_sharded=True)
        for p in [(4, 64, 128, 2, 1, 4), (8, 64, 256, 4, 2, 4)]
    },
    **{f"width_col_major-{p}": _width_col_major(*p) for p in [(4, 64, 128, 2, 2, 2), (8, 64, 256, 3, 2, 4)]},
    **{
        f"block_col_major-{p}": _sharded_out(B_, TILE, *p, orientation=ttnn.ShardOrientation.COL_MAJOR)
        for p in [(4, 64, 128, 2, 2, 2), (8, 64, 256, 3, 2, 4)]
    },
    **{
        f"width_input_b_col_major-{p}": _sharded_out(W_, TILE, *p, b_sharded="col")
        for p in [(4, 64, 128, 2, 2, 2), (8, 64, 256, 3, 2, 4)]
    },
    **{f"height_col_major-B{B}": _height_col_major(B, gy, gx) for B, gy, gx in [(4, 2, 2), (8, 2, 4)]},
    **{
        f"sharded_in_interleaved_out-{n}": _sharded_in_interleaved_out(s, gy, gx)
        for n, s, gy, gx in [("H1x4", H_, 1, 4), ("W1x4", W_, 1, 4), ("W2x2", W_, 2, 2), ("B2x2", B_, 2, 2)]
    },
    **{f"block_batch_divisibility-B{B}": _sharded_in_interleaved_out(B_, 2, 2, B=B) for B in [6, 5]},
    **{f"dram_sharded-B{B}": _dram_sharded(B, b, D) for B, b, D in [(8, 3, 64), (4, 2, 32)]},
    **{f"nd_sharded-B{B}": _nd_sharded(B, H, W, b) for B, H, W, b in [(4, 32, 32, 2), (8, 32, 64, 3)]},
    **{
        f"dim{dim}-{lay}": _dim(sa, b, dim, layout)
        for sa, b, dim in [
            ((8, 1, 32, 32), 3, 0),
            ((4, 6, 32, 32), 2, 1),
            ((4, 3, 8, 32), 4, 2),
            ((2, 3, 4, 64), 8, 3),
            ((4, 3, 8, 32), 5, -1),
            ((4, 3, 8, 32), 3, -2),
        ]
        for lay, layout in [("rm", RM), ("tile", TILE)]
    },
    **{f"program_cache-{n}": _program_cache(s) for n, s in [("interleaved_tile", False), ("height_sharded", True)]},
    **{f"nd_output-dim{dim}": _nd_output(dim) for dim in [0, 3]},
    **{
        f"specless-{n}": _specless(k)
        for n, k in [
            ("H", ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
            ("W", ttnn.TensorMemoryLayout.WIDTH_SHARDED),
            ("B", ttnn.TensorMemoryLayout.BLOCK_SHARDED),
        ]
    },
    **{f"tt_eager-B{B}-b{b}-D{D}": _tt_eager(B, b, D) for B, b in [(32, 6), (16, 3)] for D in [4, 16, 1024, 4096]},
}


def _same_output(ours, ref, label):
    assert list(ours.shape) == list(ref.shape), f"[{label}] shape {ours.shape} vs {ref.shape}"
    assert list(ours.padded_shape) == list(
        ref.padded_shape
    ), f"[{label}] padded {ours.padded_shape} vs {ref.padded_shape}"
    assert ours.dtype == ref.dtype, f"[{label}] dtype {ours.dtype} vs {ref.dtype}"
    assert ours.layout == ref.layout, f"[{label}] layout {ours.layout} vs {ref.layout}"
    assert ours.memory_config() == ref.memory_config(), f"[{label}] {ours.memory_config()} vs {ref.memory_config()}"
    got, want = ttnn.to_torch(ours), ttnn.to_torch(ref)
    assert torch.equal(got, want), f"[{label}] {(got != want).sum().item()} elements differ"


@pytest.mark.parametrize("case", sorted(CASES))
def test_ttnn_call_form(device, case):
    torch.manual_seed(0)
    assert not hasattr(g6_module, "NATIVE_FALLBACK"), "the native fallback must be gone"
    ids, a, b, kwargs = CASES[case](device)
    ref = ttnn.indexed_fill(ids, a, b, **kwargs)
    ours = g6_indexed_fill(ids, a, b, **kwargs)
    _same_output(ours, ref, case)


@pytest.mark.parametrize("dim", [4, -5])
def test_dim_out_of_bounds(device, expect_error, dim):
    ids = _ids(device, 4, 2)
    a, b = _t(device, (4, 1, 32, 32), RM), _t(device, (2, 1, 32, 32), RM)
    with expect_error(RuntimeError, "is out of bounds for rank"):
        g6_indexed_fill(ids, a, b, dim=dim)


def test_program_cache_one_entry_per_call_form(device):
    """Two calls with fresh tensors of one form build one program (ttnn's program-cache test)."""
    held = []
    for i in range(2):
        ids, a, b, kwargs = _program_cache(False)(device)
        held.append(g6_indexed_fill(ids, a, b, **kwargs))
        held.extend([ids, a, b])
        if i == 0:
            entries = device.num_program_cache_entries()
    assert device.num_program_cache_entries() == entries
