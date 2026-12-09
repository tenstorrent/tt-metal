"""Refinement 11: no program is compiled inside a trace capture.

For every call form: call gen_reshape once (the warm-up; its output stays alive, as a caller's would, so the L1
frontier moves between the two calls), capture a trace of a second call of the same form, check the capture added no
program-cache entry (a compile inside the capture is a TT_FATAL: "Cannot load new binaries during trace capture"),
then write fresh data into the input, replay the trace and compare with ttnn.reshape bit for bit.
"""
import pytest
import torch
import ttnn

from ttnn.operations.gen_reshape import gen_reshape

from .test_model_call_forms import FORMS, _args, _bits, _memory_config, DRAM, L1, RM, TILE, BF16, BF8, I32

pytestmark = pytest.mark.use_module_device({"trace_region_size": 1 << 20})

F32 = ttnn.float32

# (id, input shape, dtype, layout, placement, shape, padded_shape or None, Shape-typed args)
EXTRA_FORMS = [
    ("ttnn-tile-rows-dram", (1, 64, 1024), BF16, TILE, DRAM, (1, 64, 8, 128), None, False),
    ("ttnn-tile-rows-l1", (1, 64, 1024), BF16, TILE, L1, (1, 64, 8, 128), None, False),
    ("ttnn-lcm-f32", (1, 1, 2048, 64), F32, TILE, DRAM, (1, 1, 4096, 32), None, False),
    ("ttnn-demoted", (1, 1, 64, 96), BF16, TILE, DRAM, (1, 1, 32, 192), None, False),
    ("rm-dram-small", (12, 100), BF16, RM, DRAM, (12, 10, 10), None, False),
    ("rm-l1-small", (12, 100), BF16, RM, L1, (12, 10, 10), None, False),
    ("rm-dram-large", (1, 256, 4096), BF16, RM, DRAM, (1, 1024, 1024), None, False),
    ("tile-l1-large", (1, 1, 512, 2048), BF16, TILE, L1, (1, 1, 2048, 512), None, False),
    ("tile-dram-unaligned", (3, 50, 70), BF16, TILE, DRAM, (7, 15, 100), None, False),
]

CASES = [f for f in FORMS] + EXTRA_FORMS


def _fresh(shape, dtype, seed):
    torch.manual_seed(seed)
    if dtype == I32:
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.float32)


def _warm_then_capture(device, x, call):
    warm = call()
    entries = device.num_program_cache_entries()
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        out = call()
    finally:
        ttnn.end_trace_capture(device, tid, cq_id=0)
    assert device.num_program_cache_entries() == entries, "the captured call compiled a program"
    return warm, out, tid


def _replay_and_check(device, x, tid, out, ref_call, shape, dtype, layout):
    fresh = _fresh(list(x.shape), dtype, seed=7)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(fresh, dtype=dtype, layout=layout), x)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(device, tid)
    ref = ref_call()
    g, r = _bits(out), _bits(ref)
    assert g.shape == r.shape and torch.equal(g, r), "replayed trace differs from ttnn.reshape on fresh data"


@pytest.mark.parametrize("form", CASES, ids=[f[0] for f in CASES])
def test_warm_call_traces(device, form):
    _, in_shape, dtype, layout, placement, shape, padded, shape_objs = form
    x = ttnn.from_torch(
        _fresh(list(in_shape), dtype, seed=0),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=_memory_config(placement),
    )
    args = _args(shape, padded, shape_objs)
    warm, out, tid = _warm_then_capture(device, x, lambda: gen_reshape(x, *args))
    _replay_and_check(device, x, tid, out, lambda: ttnn.reshape(x, *args), shape, dtype, layout)
    ttnn.deallocate(warm)


def test_sub_core_grids_traces(device):
    grids = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 1))])
    x = ttnn.from_torch(_fresh([1, 64, 1024], BF16, 0), dtype=BF16, layout=TILE, device=device)
    warm, out, tid = _warm_then_capture(device, x, lambda: gen_reshape(x, [1, 64, 8, 128], sub_core_grids=grids))
    _replay_and_check(device, x, tid, out, lambda: ttnn.reshape(x, [1, 64, 8, 128]), None, BF16, TILE)
    ttnn.deallocate(warm)


def test_pad_value_traces(device):
    x = ttnn.from_torch(_fresh([1, 1, 64, 96], BF16, 0), dtype=BF16, layout=TILE, device=device)
    call = lambda: gen_reshape(x, [1, 3, 32, 64], pad_value=0.0)
    warm, out, tid = _warm_then_capture(device, x, call)
    _replay_and_check(device, x, tid, out, lambda: ttnn.reshape(x, [1, 3, 32, 64]), None, BF16, TILE)
    ttnn.deallocate(warm)


@pytest.mark.parametrize("out_mc", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["out_dram", "out_l1"])
def test_l1_pressure_traces(device, out_mc):
    """A plan fitted to the free L1 a caller leaves (the L1 budget): a warm-up under that pressure, then a capture.
    out_l1: the warm-up's output moves the L1 frontier, so the budget seen by the captured call differs."""
    x = ttnn.from_torch(_fresh([1, 1, 512, 2048], BF16, 0), dtype=BF16, layout=TILE, device=device)
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    tiles_per_bank = (view.largest_contiguous_bytes_free_per_bank - 256 * 1024) // 2048
    if tiles_per_bank <= 0:
        pytest.skip("L1 already has less free space than the test needs")
    hog = ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, tiles_per_bank * view.num_banks * 32)), BF16, TILE, device, ttnn.L1_MEMORY_CONFIG
    )
    call = lambda: gen_reshape(x, [1, 1, 2048, 512], memory_config=out_mc)
    warm, out, tid = _warm_then_capture(device, x, call)
    _replay_and_check(device, x, tid, out, lambda: ttnn.reshape(x, [1, 1, 2048, 512]), None, BF16, TILE)
    ttnn.deallocate(warm)
    ttnn.deallocate(hog)


@pytest.mark.parametrize("form", CASES, ids=[f[0] for f in CASES])
def test_cache_entries_at_most_stock(device, form):
    """(b) test_reshape_codegen_demoted_case_runs_native counts program-cache entries: from an empty cache a call of
    gen_reshape must leave no more entries than the same call of stock ttnn.reshape leaves, and a repeat call none."""
    _, in_shape, dtype, layout, placement, shape, padded, shape_objs = form
    x = ttnn.from_torch(
        _fresh(list(in_shape), dtype, seed=0),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=_memory_config(placement),
    )
    args = _args(shape, padded, shape_objs)
    device.clear_program_cache()
    ref = ttnn.reshape(x, *args)
    stock = device.num_program_cache_entries()
    device.clear_program_cache()
    got = gen_reshape(x, *args)
    ours = device.num_program_cache_entries()
    again = gen_reshape(x, *args)
    assert device.num_program_cache_entries() == ours, "a repeat call compiled a program"
    assert ours <= stock, f"gen_reshape leaves {ours} program-cache entries, stock leaves {stock}"
    g, r = _bits(got), _bits(ref)
    assert g.shape == r.shape and torch.equal(g, r)
    for t in (ref, got, again):
        ttnn.deallocate(t)
