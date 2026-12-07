# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Refinement 2: g6_arange answers every ttnn.arange call itself.

Each case runs the same call through stock ttnn.arange (black box) and through g6_arange and compares
everything a caller can see: values (bit-exact), shape, padded shape, dtype, layout, storage (host /
device), memory config, and the per-device shards. A call stock refuses must be refused by the op with
the same kind of error (TypeError / RuntimeError / MemoryError).

Cases: every call form of ttnn_unit_test_refusals.md, the call forms of
tests/ttnn/unit_tests/operations/data_movement/test_creation.py and reduce/test_manual_seed.py, and a
systematic grid over the documented arguments (dtype x layout x memory config x ranges x call styles).
"""
import pytest
import torch

import ttnn
from ttnn.operations.g6_arange import g6_arange

BF, F32, U16, U32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.uint16, ttnn.uint32, ttnn.int32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DEV = object()  # placeholder: replaced by the device fixture

_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _shards(t):
    if not ttnn.is_tensor_storage_on_device(t):
        return [t]
    host = ttnn.from_device(t)
    try:
        parts = ttnn.get_device_tensors(host)
    except Exception:  # noqa: BLE001
        return [host]
    return list(parts) if parts else [host]


def _words(t):
    v = ttnn.to_torch(t).reshape(-1)
    return v.view(_BITS[v.dtype]) if v.dtype in _BITS else v.to(torch.int64)


def _subst(device, args, kwargs):
    args = tuple(device if a is DEV else a for a in args)
    kwargs = {k: (device if v is DEV else v) for k, v in kwargs.items()}
    return args, kwargs


def _run(fn, args, kwargs):
    try:
        return fn(*args, **kwargs), None
    except Exception as exc:  # noqa: BLE001
        return None, exc


_KINDS = (TypeError, MemoryError, RuntimeError)


def _kind(exc):
    for k in _KINDS:
        if isinstance(exc, k):
            return k
    return type(exc)


def _golden_refused(args, kwargs):
    """The three forms the op's read-only golden suite pins as refusals (test_regression.py::test_refused_calls)
    although stock answers them: a bool scalar, start == end, a uint32 value outside [0, 2**32). The op raises
    ValueError for these (Refinement 2b); every other form must match stock."""
    if "start" in kwargs or "end" in kwargs or "step" in kwargs:
        return False
    rng = list(args) if len(args) != 1 else [0, args[0]]
    if any(isinstance(v, bool) for v in rng):
        return True
    try:
        start, end = int(rng[0]), int(rng[1])
        step = int(rng[2]) if len(rng) > 2 else 1
    except (TypeError, ValueError):
        return False
    if step == 0 or (step > 0 and start > end) or (step < 0 and start < end):
        return False  # stock refuses these too (RuntimeError); compared by kind
    if start == end:
        return True
    if kwargs.get("dtype") == U32:
        n = -((start - end) // step)
        last = start + (n - 1) * step
        return not (0 <= start < 2**32 and 0 <= last < 2**32)
    return False


def compare(device, args, kwargs):
    args, kwargs = _subst(device, args, kwargs)
    ref, ref_exc = _run(ttnn.arange, args, kwargs)
    got, got_exc = _run(g6_arange, args, kwargs)
    if ref_exc is None and _golden_refused(args, kwargs):
        assert isinstance(got_exc, ValueError), f"golden-contract refusal expected, g6_arange gave {got_exc!r}"
        return
    if ref_exc is not None:
        assert got_exc is not None, f"stock raised {type(ref_exc).__name__}, g6_arange returned a tensor"
        assert _kind(got_exc) is _kind(ref_exc), f"stock raised {type(ref_exc).__name__}, g6_arange {got_exc!r}"
        return
    assert got_exc is None, f"stock answered, g6_arange raised {got_exc!r}"
    assert list(got.shape) == list(ref.shape)
    assert list(got.padded_shape) == list(ref.padded_shape)
    assert got.dtype == ref.dtype
    assert got.layout == ref.layout
    on_ref = ttnn.is_tensor_storage_on_device(ref)
    assert ttnn.is_tensor_storage_on_device(got) == on_ref
    assert got.storage_type() == ref.storage_type()
    if on_ref:
        assert got.memory_config() == ref.memory_config()
    ref_parts, got_parts = _shards(ref), _shards(got)
    assert len(got_parts) == len(ref_parts)
    for a, b in zip(got_parts, ref_parts):
        wa, wb = _words(a), _words(b)
        assert wa.numel() == wb.numel()
        if not torch.equal(wa, wb):
            bad = (wa != wb).nonzero().reshape(-1)
            i = int(bad[0])
            pytest.fail(
                f"{bad.numel()} of {wb.numel()} values differ; first at {i}: got {int(wa[i])} stock {int(wb[i])}"
            )


# --- every call form of ttnn_unit_test_refusals.md --------------------------------------------
REFUSAL_FORMS = [
    pytest.param((4, 100, 1), {"device": DEV, "dtype": BF}, id="refusal_bf16"),
    pytest.param((4, 100, 1), {"device": DEV, "layout": TILE}, id="refusal_no_dtype_tile"),
    pytest.param((0, 0, 1), {"device": DEV, "dtype": BF}, id="refusal_empty"),
    pytest.param((0, 10, 3), {}, id="refusal_no_device"),
    pytest.param((10,), {}, id="refusal_end_only"),
]


@pytest.mark.parametrize("args, kwargs", REFUSAL_FORMS)
def test_refusal_forms(device, args, kwargs):
    compare(device, args, kwargs)


# --- the call forms of ttnn's own unit tests ---------------------------------------------------
def test_creation_defaults(device):
    for args, kwargs in [((0, 10, 3), {}), ((10,), {}), ((0, 10), {})]:
        compare(device, args, kwargs)
    out = g6_arange(0, 10)
    assert out.layout == RM and out.dtype == BF


def test_manual_seed_forms(device):
    compare(device, (0, 32), {"dtype": U32, "layout": ttnn.Layout.ROW_MAJOR, "device": DEV})
    compare(device, (1, 33), {"dtype": U32, "layout": ttnn.Layout.ROW_MAJOR, "device": DEV})


_STARTS = [4, 8, 16, 0, 201, 135, 98]
_ENDS = [100, 103, 226, 300, 3, 1, 0]
_STEPS = [1, 2, 3, 5, 0, -1, -3, -4]


@pytest.mark.parametrize("layout", [RM, TILE], ids=["rm", "tile"])
def test_creation_grid(device, layout):
    """test_arange / test_arange_tile_layout: every (start, end, step), the invalid ones included."""
    for start in _STARTS:
        for end in _ENDS:
            for step in _STEPS:
                kwargs = {"device": DEV}
                if layout == TILE:
                    kwargs["layout"] = TILE
                else:
                    kwargs["dtype"] = BF
                compare(device, (start, end, step), kwargs)


# --- systematic grid over the documented arguments --------------------------------------------
RANGES = [
    (0, 1, 1),
    (-5, 70, 2),
    (98, 0, -3),
    (7, 7, 1),  # empty
    (0, 1000, 1),
    (-(2**31) - 40, -(2**31) + 1000, 3),  # int32 wrap
    (2**32 - 70, 2**32 + 70, 1),  # uint32 wrap
    (2**24 + 2**16 - 100, 2**24 + 2**16 + 2000, 1),  # bf16 / f32 rounding
    (-(2**40), 2**40, 2**33 + 1),  # large magnitudes, rounding path
    (5, 5 + 37 * 3001, 37),  # ragged multi-core
]


@pytest.mark.parametrize("dtype", [BF, F32, U16, U32, I32], ids=["bf16", "f32", "u16", "u32", "i32"])
@pytest.mark.parametrize("layout", [RM, TILE], ids=["rm", "tile"])
def test_grid_dtype_layout(device, dtype, layout):
    for start, end, step in RANGES:
        compare(device, (start, end, step), {"dtype": dtype, "layout": layout, "device": DEV})


@pytest.mark.parametrize("dtype", [BF, F32, U32], ids=["bf16", "f32", "u32"])
@pytest.mark.parametrize("layout", [RM, TILE], ids=["rm", "tile"])
def test_grid_host(device, dtype, layout):
    for start, end, step in RANGES[:6]:
        compare(device, (start, end, step), {"dtype": dtype, "layout": layout})


def _sharded_configs():
    return {
        "width_tile": (
            TILE,
            ttnn.create_sharded_memory_config(
                (32, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
            ),
            128,
        ),
        "height_tile": (
            TILE,
            ttnn.create_sharded_memory_config(
                (32, 128), ttnn.CoreGrid(y=1, x=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
            ),
            128,
        ),
        "width_rm": (
            RM,
            ttnn.create_sharded_memory_config(
                (1, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
            ),
            128,
        ),
        "width_tile_8": (
            TILE,
            ttnn.create_sharded_memory_config(
                (32, 128), ttnn.CoreGrid(y=1, x=8), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
            ),
            1000,
        ),
        "width_rm_8": (
            RM,
            ttnn.create_sharded_memory_config(
                (1, 128), ttnn.CoreGrid(y=1, x=8), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
            ),
            1000,
        ),
    }


@pytest.mark.parametrize("dtype", [BF, F32, U16, I32], ids=["bf16", "f32", "u16", "i32"])
def test_grid_memory_configs(device, dtype):
    for layout in (RM, TILE):
        compare(
            device,
            (-3, 997, 1),
            {"dtype": dtype, "layout": layout, "device": DEV, "memory_config": ttnn.L1_MEMORY_CONFIG},
        )
        compare(
            device,
            (-3, 997, 1),
            {"dtype": dtype, "layout": layout, "device": DEV, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        )
    for name, (layout, mc, n) in _sharded_configs().items():
        compare(device, (0, n), {"dtype": dtype, "layout": layout, "device": DEV, "memory_config": mc})
        compare(device, (n, 0, -1), {"dtype": dtype, "layout": layout, "device": DEV, "memory_config": mc})


CALL_STYLES = [
    pytest.param((10,), {"device": DEV}, id="end_pos"),
    pytest.param((), {"end": 10, "device": DEV}, id="end_kw"),
    pytest.param((), {"start": 2, "end": 10, "step": 2, "device": DEV}, id="all_kw"),
    pytest.param((3,), {"end": 10, "device": DEV}, id="start_pos_end_kw"),
    pytest.param((0, 10), {"step": 2, "device": DEV}, id="step_kw"),
    pytest.param((10,), {"dtype": F32, "device": DEV}, id="end_pos_dtype"),
    pytest.param((0, 10), {"device": DEV, "queue_id": 0}, id="queue_id"),
    pytest.param((True, 64), {"device": DEV, "dtype": F32, "layout": TILE}, id="bool_start"),
    pytest.param((-1, 31), {"device": DEV, "dtype": U32}, id="uint32_negative"),
    pytest.param((0, 64), {"device": None, "dtype": F32, "layout": TILE}, id="device_none"),
    # refused by stock -> refused by the op with the same kind of error
    pytest.param((0, 10, 0), {"device": DEV}, id="err_step_zero"),
    pytest.param((10, 0, 1), {"device": DEV}, id="err_direction"),
    pytest.param((0, 64, -1), {"device": DEV, "dtype": F32}, id="err_direction_neg"),
    pytest.param((0, 10), {"device": DEV, "dtype": ttnn.bfloat8_b}, id="err_dtype_bfp8"),
    pytest.param((0, 10, 0), {"device": DEV, "dtype": ttnn.uint8}, id="err_dtype_before_step"),
    pytest.param((0.0, 64), {"device": DEV}, id="err_float_start"),
    pytest.param((0, 64.0), {"device": DEV}, id="err_float_end"),
    pytest.param((0, 64, 1.0), {"device": DEV}, id="err_float_step"),
    pytest.param(("3", 10), {"device": DEV}, id="err_str"),
    pytest.param((2**63, 2**63 + 10), {"device": DEV}, id="err_int64_overflow"),
    pytest.param((0, 10, 1, BF), {}, id="err_4_positional"),
    pytest.param((), {"start": 2}, id="err_start_only"),
    pytest.param((), {}, id="err_no_args"),
    pytest.param((), {"end": 5, "step": 2}, id="err_end_step_kw"),
    pytest.param((0, 10), {"device": DEV, "foo": 1}, id="err_unknown_kw"),
    pytest.param((0, 10), {"device": DEV, "dtype": None}, id="err_dtype_none"),
    pytest.param((0, 10), {"device": DEV, "layout": None}, id="err_layout_none"),
    pytest.param((0, 10), {"device": DEV, "layout": "tile"}, id="err_layout_str"),
    pytest.param((0, 10), {"device": DEV, "memory_config": None}, id="err_memory_config_none"),
    pytest.param((0, 10), {"device": DEV, "output_tensor": None}, id="err_output_tensor"),
    pytest.param((0, 10, 1, DEV), {}, id="err_device_positional"),
]


@pytest.mark.parametrize("args, kwargs", CALL_STYLES)
def test_call_styles(device, args, kwargs):
    compare(device, args, kwargs)
