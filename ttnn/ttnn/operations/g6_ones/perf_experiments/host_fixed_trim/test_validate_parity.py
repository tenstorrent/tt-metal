"""validate() parity: the variant raises the same exception type (and message) as the op for
every bad input, accepts every good one, and g6_ones() rejects before any allocation."""

import enum
import importlib

import pytest
import ttnn

base = importlib.import_module("ttnn.operations.g6_ones.g6_ones")
fast = importlib.import_module("ttnn.operations.g6_ones.perf_experiments.host_fixed_trim.g6_ones")

pytestmark = [pytest.mark.use_module_device]


class IntE(enum.IntEnum):
    ONE = 1
    THIRTY_TWO = 32


def _cases(device):
    bf, f32, u32, i32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32, ttnn.int32
    T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    l1 = ttnn.L1_MEMORY_CONFIG
    dram_copy = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    good = [
        ([1, 1, 32, 128], bf, T, device, None),
        ((1, 1, 32, 128), bf, T, device, ttnn.DRAM_MEMORY_CONFIG),
        ([1, 512, 3072], bf, T, device, dram_copy),
        ([1, 1, 1, 5120], f32, T, device, None),
        ([1, 1, 1024], u32, R, device, None),
        ([IntE.ONE, 1, IntE.THIRTY_TWO], bf, T, device, None),
    ]
    bad = [
        ("abc", bf, T, device, None),
        (None, bf, T, device, None),
        ({1, 2, 3}, bf, T, device, None),
        ([1, 32], bf, T, device, None),
        ([1, 1, 1, 1, 32], bf, T, device, None),
        ([1, 1, True, 32], bf, T, device, None),
        ([1, 1, 1.0, 32], bf, T, device, None),
        ([1, 1, 0, 32], bf, T, device, None),
        ([1, 1, -1, 32], bf, T, device, None),
        ([1, 1, "32"], bf, T, device, None),
        ([1, 1, 32], "bfloat16", T, device, None),
        ([1, 1, 32], bf, "TILE", device, None),
        ([1, 1, 32], bf, T, device, l1),
        ([1, 1, 32], bf, T, device, "DRAM"),
        ([1, 1, 32], bf, T, None, None),
        ([1, 1, 32], bf, T, "device", None),
        ([1, 1, 32], i32, T, device, None),
        ([1, 1, 32], ttnn.bfloat8_b, T, device, None),
        ([1, 1, 32], bf, T, None, l1),
    ]
    return good, bad


def _outcome(fn, args):
    shape, dtype, layout, device, mc = args
    try:
        fn(shape, dtype=dtype, layout=layout, device=device, memory_config=mc)
    except Exception as e:  # noqa: BLE001 - parity of type and message is the point
        return type(e), str(e)
    return None


def test_validate_parity(device):
    good, bad = _cases(device)
    for args in good:
        assert _outcome(base.validate, args) is None
        assert _outcome(fast.validate, args) is None
    for args in bad:
        b, f = _outcome(base.validate, args), _outcome(fast.validate, args)
        assert b is not None, f"base accepted {args}"
        assert b == f, f"{args}: base {b} vs variant {f}"
        # g6_ones itself rejects the same way (before any allocation)
        assert _outcome(fast.g6_ones, args) == b
    print(f"\nPARITY: {len(good)} good accepted, {len(bad)} bad rejected identically", flush=True)


def test_int_subclass_shape_shares_key(device):
    """An IntEnum shape is the same shape: correct output, no extra program."""
    device.enable_program_cache()
    fast.g6_ones([1, 1, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    before = device.num_program_cache_entries()
    o = fast.g6_ones([IntE.ONE, 1, IntE.THIRTY_TWO], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    assert device.num_program_cache_entries() == before
    assert bool((ttnn.to_torch(o) == 1).all())
