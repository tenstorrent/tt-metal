# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 1 guard: validate()'s host fast path must give the same verdict
(accept, or the same exception class + message) as the generic registry walk,
and the raw-allocation path must produce the same tensor as the wrapped one."""

import pytest

import sys

import ttnn
from ttnn.operations.gen_empty import gen_empty

mod = sys.modules["ttnn.operations.gen_empty.gen_empty"]


def _ws(shard_shape, buffer_type=ttnn.BufferType.L1, layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED):
    return ttnn.MemoryConfig(
        layout,
        buffer_type,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 3))}),
            list(shard_shape),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


_BF, _T = ttnn.bfloat16, ttnn.TILE_LAYOUT
_DRAM = ttnn.DRAM_MEMORY_CONFIG

# (shape, dtype, layout, memory_config) — accepted, malformed, and unsupported requests.
REQUESTS = {
    "c1": ((1, 1, 1, 5120), _BF, _T, _DRAM),
    "c1_list": ([1, 1, 1, 5120], _BF, _T, _DRAM),
    "c8": ((1, 16, 1, 5120), _BF, _T, _DRAM),
    "c3": ((1, 1, 32, 20480), _BF, _T, _ws((32, 512))),
    "rank3": ((1, 1, 5120), _BF, _T, _DRAM),
    "rank5": ((1, 1, 1, 1, 5120), _BF, _T, _DRAM),
    "zero_dim": ((1, 0, 1, 5120), _BF, _T, _DRAM),
    "neg_dim": ((1, -1, 1, 5120), _BF, _T, _DRAM),
    "bool_dim": ((1, True, 1, 5120), _BF, _T, _DRAM),
    "bool_alias_c1": ((True, True, True, 5120), _BF, _T, _DRAM),  # == (1,1,1,5120) by value/hash
    "float_dim": ((1, 1.0, 1, 5120), _BF, _T, _DRAM),
    "float_alias_c1": ((1.0, 1, 1, 5120), _BF, _T, _DRAM),
    "shape_str": ("1115", _BF, _T, _DRAM),
    "shape_none": (None, _BF, _T, _DRAM),
    "l1_interleaved": ((1, 1, 1, 5120), _BF, _T, ttnn.L1_MEMORY_CONFIG),
    "mc_none": ((1, 1, 1, 5120), _BF, _T, None),
    "mc_str": ((1, 1, 1, 5120), _BF, _T, "dram"),
    "shard_not_covering": ((1, 1, 32, 20480), _BF, _T, _ws((32, 256))),
    "shard_bad_height": ((1, 1, 64, 20480), _BF, _T, _ws((32, 512))),
    "dram_width_sharded": ((1, 1, 32, 20480), _BF, _T, _ws((32, 512), buffer_type=ttnn.BufferType.DRAM)),
    "l1_height_sharded": ((1, 1, 32, 20480), _BF, _T, _ws((32, 512), layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)),
    "dtype_f32": ((1, 1, 1, 5120), ttnn.float32, _T, _DRAM),
    "layout_rm": ((1, 1, 1, 5120), _BF, ttnn.ROW_MAJOR_LAYOUT, _DRAM),
    "dtype_f32_bad_shape": ((1, 1, 5120), ttnn.float32, _T, _DRAM),
}


def _verdict(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
        return ("ok", None)
    except Exception as e:  # noqa: BLE001
        return (type(e), str(e))


@pytest.mark.parametrize("name", list(REQUESTS))
def test_fast_path_matches_generic(device, name):
    shape, dtype, layout, mc = REQUESTS[name]
    # Seed the accepted-request memo with the legal c1 / c3 values, so the
    # aliasing requests (True / 1.0 hash equal to 1) meet a populated memo.
    for seed in ("c1", "c3"):
        s_shape, s_dtype, s_layout, s_mc = REQUESTS[seed]
        mod.validate(s_shape, dtype=s_dtype, layout=s_layout, device=device, memory_config=s_mc)
    if mod._is_ttnn_form(shape, (), dtype, layout, device, mc):
        # Refinement 3: outside the spec's cell (non list/tuple shape, other
        # dtype/layout) the all-keyword call takes the ttnn.empty contract.
        generic = _verdict(mod._validate_ttnn_form, shape, dtype, layout, device, mc)
    else:
        generic = _verdict(mod._validate_generic, shape, dtype, layout, device, mc)
    # twice: first sight (inlined checks) and second sight (memo hit)
    for _ in range(2):
        fast = _verdict(mod.validate, shape, dtype=dtype, layout=layout, device=device, memory_config=mc)
        assert fast == generic
    if generic[0] == "ok":
        spec = mod.validate(shape, dtype=dtype, layout=layout, device=device, memory_config=mc)
        assert spec == ttnn.TensorSpec(tuple(int(d) for d in shape), dtype, layout, mc)


@pytest.mark.parametrize("bad_device", [None, "device", 0])
def test_fast_path_bad_device(device, bad_device):
    args = ((1, 1, 1, 5120), _BF, _T, bad_device, _DRAM)
    fast = _verdict(mod.validate, args[0], dtype=_BF, layout=_T, device=bad_device, memory_config=_DRAM)
    generic = _verdict(mod._validate_generic, *args)
    assert fast[0] is ValueError and fast == generic


@pytest.mark.parametrize("name", ["c1", "c1_list", "c3"])
def test_raw_and_wrapped_alloc_agree(device, name):
    shape, dtype, layout, mc = REQUESTS[name]
    n_prog = device.num_program_cache_entries()
    ref = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, mc)
    a = gen_empty(shape, dtype=dtype, layout=layout, device=device, memory_config=mc)
    # Force the wrapped (instrumented) path and compare the result metadata.
    saved = mod._ALLOC_RAW_OK
    mod._ALLOC_RAW_OK = False
    try:
        b = gen_empty(shape, dtype=dtype, layout=layout, device=device, memory_config=mc)
    finally:
        mod._ALLOC_RAW_OK = saved
    assert a.spec == ref.spec and b.spec == ref.spec
    assert len({a.buffer_address(), b.buffer_address(), ref.buffer_address()}) == 3  # new storage each call
    for t in (a, b, ref):
        ttnn.deallocate(t)
    assert device.num_program_cache_entries() == n_prog


def test_spec_memo_survives_caller_mutation(device, expect_error):
    """The caller's MemoryConfig exposes a live shard_spec reference; mutating it
    after a call must not let the memo serve a spec for the old value."""
    shape = (1, 1, 32, 20480)
    mc = _ws((32, 512))
    a = gen_empty(shape, dtype=_BF, layout=_T, device=device, memory_config=mc)
    # mutate the caller's config in place into a non-covering one -> must refuse
    mc.shard_spec.shape = [32, 256]
    assert list(mc.shard_spec.shape) == [32, 256]
    with expect_error(ValueError, "shard width"):
        gen_empty(shape, dtype=_BF, layout=_T, device=device, memory_config=mc)
    # a covering config of another geometry -> spec must follow the new value
    mc2 = _ws((32, 512))
    b = gen_empty(shape, dtype=_BF, layout=_T, device=device, memory_config=mc2)
    # mutate the returned tensor's spec view (if it is a live reference) and re-call
    try:
        b.memory_config().shard_spec.shape = [64, 64]
    except Exception:  # noqa: BLE001
        pass
    c = gen_empty(shape, dtype=_BF, layout=_T, device=device, memory_config=_ws((32, 512)))
    assert list(c.memory_config().shard_spec.shape) == [32, 512]
    assert c.spec == a.spec
    for t in (a, b, c):
        ttnn.deallocate(t)
