"""bench_micro.py - per-piece host cost inside validate / call key / patch (no dispatch).

Run: scripts/run_safe_pytest.sh ttnn/ttnn/operations/g6_ones/perf_experiments/host_fixed_trim/bench_micro.py -s
"""

import importlib
import time

import pytest
import ttnn

fast = importlib.import_module("ttnn.operations.g6_ones.perf_experiments.host_fixed_trim.g6_ones")
fast_pd = importlib.import_module("ttnn.operations.g6_ones.perf_experiments.host_fixed_trim.g6_ones_program_descriptor")

N = 20000
pytestmark = [pytest.mark.use_module_device]


def _t(fn):
    for _ in range(100):
        fn()
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    return (time.perf_counter() - t0) / N * 1e6


def test_micro(device):
    shape = [1, 1, 32, 128]
    dt, lay = ttnn.bfloat16, ttnn.TILE_LAYOUT
    mc = ttnn.DRAM_MEMORY_CONFIG
    DT, LT = ttnn.DataType, ttnn.Layout
    dev_types = fast._DEVICE_TYPES
    r = {}
    r["empty_call"] = _t(lambda: None)
    r["isinstance_dtype"] = _t(lambda: isinstance(dt, DT))
    r["attr_ttnn_DataType"] = _t(lambda: ttnn.DataType)
    r["isinstance_device"] = _t(lambda: isinstance(device, dev_types))
    r["dtype_in_supported"] = _t(lambda: dt in fast._SUPPORTED_DTYPES)
    r["hash_dtype"] = _t(lambda: hash(dt))
    r["shape_loop"] = _t(lambda: [d for d in shape if type(d) is not int or d < 1])
    r["validate_args_fast"] = _t(lambda: fast._validate_arguments(shape, dt, lay, device, mc))
    r["validate_fast"] = _t(lambda: fast.validate(shape, dtype=dt, layout=lay, device=device, memory_config=mc))
    r["key_enum"] = _t(lambda: hash((id(device), tuple(shape), dt, lay)))
    r["key_id"] = _t(lambda: hash((id(device), tuple(shape), id(dt), id(lay))))
    print("\nMICRO types:", type(dt), type(dt).__mro__, type(device).__mro__, flush=True)

    out = fast.g6_ones(shape, dtype=dt, layout=lay, device=device)
    entry = fast_pd._CALL_CACHE[(id(device), tuple(shape), dt, lay)][1]
    desc, cores = entry
    r["patch_current"] = _t(lambda: fast_pd.patch_program_descriptor(entry, out))
    r["desc_kernels_attr"] = _t(lambda: desc.kernels)
    r["buffer_address"] = _t(lambda: out.buffer_address())
    kernels = desc.kernels
    print("MICRO kernels type:", type(kernels), type(kernels[0].runtime_args), flush=True)
    # cached per-core arg handles (valid only if these are references into the descriptor)
    handles = [k.runtime_args[x][y] for k in desc.kernels for (x, y) in cores]
    print("MICRO handle type:", type(handles[0]), flush=True)

    def patch_handles():
        a = out.buffer_address()
        for h in handles:
            h[0] = a

    r["patch_handles"] = _t(patch_handles)
    # does a handle write land in the descriptor?
    for h in handles:
        h[0] = 12345
    seen = desc.kernels[0].runtime_args[cores[0][0]][cores[0][1]][0]
    print(f"MICRO handle write visible in descriptor: {seen == 12345}", flush=True)
    fast_pd.patch_program_descriptor(entry, out)
    line = " ".join(f"{k}={v:.3f}" for k, v in r.items())
    print(f"MICRO us: {line}", flush=True)
