"""bench_host_fixed.py - host wall time per call: real g6_ones vs the host_fixed_trim variant.

Adapted from generated/meta/g6_ones/bench/host_breakdown.py (same block form: 3 warm-ups,
CALLS back-to-back calls, one synchronize at the end of a block that dispatches).
One HOSTF line per case, each sub-lever timed alone. Correctness gate first (ones, spec, cache).
Run: scripts/run_safe_pytest.sh ttnn/ttnn/operations/g6_ones/perf_experiments/host_fixed_trim/bench_host_fixed.py -s
"""

import importlib
import time

import pytest
import ttnn

base = importlib.import_module("ttnn.operations.g6_ones.g6_ones")
base_pd = importlib.import_module("ttnn.operations.g6_ones.g6_ones_program_descriptor")
fast = importlib.import_module("ttnn.operations.g6_ones.perf_experiments.host_fixed_trim.g6_ones")
fast_pd = importlib.import_module("ttnn.operations.g6_ones.perf_experiments.host_fixed_trim.g6_ones_program_descriptor")

CALLS = 51
CASES = {
    "c1": ([1, 1, 32, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "c2": ([1, 512, 3072], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "c3": ([1, 1, 1, 5120], ttnn.float32, ttnn.TILE_LAYOUT),
    "c4": ([1, 1, 1024], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
}
ONE = {ttnn.bfloat16: 1.0, ttnn.float32: 1.0, ttnn.uint32: 1}

pytestmark = [pytest.mark.use_module_device]


def _block(fn, device, sync=True):
    for _ in range(3):
        fn()
    ttnn.synchronize_device(device)
    keep = []
    t0 = time.perf_counter()
    for _ in range(CALLS):
        keep.append(fn())
    if sync:
        ttnn.synchronize_device(device)
    us = (time.perf_counter() - t0) / CALLS * 1e6
    return us, keep


def _check(out, shape, dtype):
    import torch  # local: no global torch import under ttnn/

    t = ttnn.to_torch(out)
    assert list(t.shape) == list(shape)
    assert bool((t == ONE[dtype]).all()), "not all ones"


@pytest.mark.parametrize("case", list(CASES))
def test_host_fixed(case, device):
    shape, dtype, layout = CASES[case]
    kw = dict(dtype=dtype, layout=layout, device=device)
    mc = ttnn.DRAM_MEMORY_CONFIG

    # --- correctness gate: variant output, spec equality, one program per call -----------------
    device.enable_program_cache()
    device.clear_program_cache()
    fast._CALL_CACHE.clear() if hasattr(fast, "_CALL_CACHE") else None
    fast_pd._DESCRIPTOR_CACHE.clear()
    fast_pd._CALL_CACHE.clear()
    added = []
    for _ in range(2):
        before = device.num_program_cache_entries()
        o = fast.g6_ones(shape, memory_config=mc, **kw)
        added.append(device.num_program_cache_entries() - before)
        _check(o, shape, dtype)
    assert added == [1, 0], f"program cache adds {added}"
    ref = base.g6_ones(shape, memory_config=mc, **kw)
    assert o.spec == ref.spec, f"spec differs: {o.spec} vs {ref.spec}"
    del o, ref

    res = {}
    # --- totals (memory_config as the golden suite passes it) ------------------------------------
    fast_fn = lambda: fast.g6_ones(shape, memory_config=mc, **kw)
    fns = {
        "stock": (None, lambda: ttnn.ones(shape, **kw)),
        "base": (None, lambda: base.g6_ones(shape, memory_config=mc, **kw)),
        "fast": (False, fast_fn),  # through ttnn's FastOperation wrappers
        "fastguard": ("guarded", fast_fn),  # proposed default
        "fastraw": (True, fast_fn),  # bound functions unconditionally
    }
    for order in (("stock", "base", "fast", "fastguard", "fastraw"), ("fastraw", "fastguard", "fast", "base", "stock")):
        for who in order:
            mode, fn = fns[who]
            if mode is not None:
                fast.USE_RAW_BINDINGS = mode
            us, k = _block(fn, device)
            res.setdefault(f"{who}_total", []).append(us)
            del k
    fast.USE_RAW_BINDINGS = "guarded"
    res = {k: min(v) for k, v in res.items()}

    # --- lever 1: validate ------------------------------------------------------------------------
    res["validate_base"], _ = _block(lambda: base.validate(shape, memory_config=mc, **kw), device, sync=False)
    res["validate_fast"], _ = _block(lambda: fast.validate(shape, memory_config=mc, **kw), device, sync=False)
    res["validate_base_mcNone"], _ = _block(lambda: base.validate(shape, **kw), device, sync=False)
    res["validate_fast_mcNone"], _ = _block(lambda: fast.validate(shape, **kw), device, sync=False)

    # --- lever 2: allocation ----------------------------------------------------------------------
    res["shape_ctor"], _ = _block(lambda: ttnn.Shape(list(shape)), device, sync=False)
    res["alloc_base"], outs = _block(
        lambda: ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG),
        device,
        sync=False,
    )
    spec = ttnn.TensorSpec(ttnn.Shape(list(shape)), dtype, layout, ttnn.DRAM_MEMORY_CONFIG)
    res["alloc_spec"], outs2 = _block(lambda: ttnn.allocate_tensor_on_device(spec, device), device, sync=False)
    out = outs[0]
    del outs2

    # --- lever 3: cache key / descriptor lookup ---------------------------------------------------
    res["grid_query"], _ = _block(lambda: device.compute_with_storage_grid_size(), device, sync=False)
    res["pages_query"], _ = _block(lambda: (out.buffer_num_pages(), out.buffer_page_size()), device, sync=False)
    res["desc_base"], _ = _block(lambda: base_pd.get_program_descriptor(device, out), device, sync=False)
    ck = (id(device), tuple(shape), id(dtype), id(layout))
    _, _, d_fast, slots = fast_pd._CALL_CACHE[ck]
    entry = next(v for v in fast_pd._DESCRIPTOR_CACHE.values() if v[0] is d_fast)
    res["callkey_lookup"], _ = _block(
        lambda: (fast_pd._CALL_CACHE.get((id(device), tuple(shape), id(dtype), id(layout))), fast_pd.knob_key()),
        device,
        sync=False,
    )
    res["patch_walk"], _ = _block(lambda: fast_pd.patch_program_descriptor(entry, out), device, sync=False)

    def _patch_slots():
        a = out.buffer_address()
        for sl in slots:
            sl[0] = a

    res["patch_slots"], _ = _block(_patch_slots, device, sync=False)
    res["alloc_spec_raw"], outs3 = _block(lambda: fast._RAW_ALLOCATE(spec, device), device, sync=False)
    del outs3

    # --- lever 4: generic_op with / without custom_program_hash ----------------------------------
    d_base = base_pd.get_program_descriptor(device, out)
    fast_pd.patch_program_descriptor(entry, out)
    assert d_base.custom_program_hash is None and d_fast.custom_program_hash is not None
    gops = {
        "gop_base": lambda: ttnn.generic_op([out], d_base),
        "gop_fast": lambda: ttnn.generic_op([out], d_fast),
        "gop_fast_raw": lambda: fast._RAW_GENERIC_OP([out], d_fast),
    }
    for order in (("gop_base", "gop_fast", "gop_fast_raw"), ("gop_fast_raw", "gop_fast", "gop_base")):
        for who in order:
            us, _ = _block(gops[who], device)
            res.setdefault(who, []).append(us)
    for g in gops:
        res[g] = min(res[g])
    del outs, out

    line = " ".join(f"{k}={v:.2f}" for k, v in res.items())
    print(f"\nHOSTF case={case} us_per_call: {line}", flush=True)
