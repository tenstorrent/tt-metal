# DEVICE KERNEL DURATION of the fused users of logical_not_tile / *z_tile / sign_tile: median of 40 calls (4 reads of 10) per
# config, the shapes of S/ab/kperf.py. Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
# TT_METAL_PROFILER_CPP_POST_PROCESS=1.   fperf.py <out.json> <case:dtype,...> [probe]
#   probe: one interleaved config per case, no profiler needed; prints whether ttnn accepts the case.
import json
import os
import statistics
import sys

import torch
import ttnn

out_file = sys.argv[1]
combos = [c.split(":") for c in sys.argv[2].split(",")]
probe = len(sys.argv) > 3 and sys.argv[3] == "probe"
CALLS, READS, WARMUP = 10, 4, 2
KEY = "DEVICE KERNEL DURATION [ns]"
U = ttnn.UnaryOpType

SHARDED = [  # (H, W, strategy, grid y, grid x)
    (512, 512, "height", 2, 8), (512, 512, "width", 2, 8), (512, 512, "block", 8, 8),
    (1024, 1024, "height", 4, 8), (1024, 1024, "width", 4, 8), (1024, 1024, "block", 8, 8),
    (2048, 2048, "height", 8, 8), (2048, 2048, "width", 8, 8), (2048, 2048, "block", 8, 8),
]
INTERLEAVED = [(1, 1, 32, 32), (1, 1, 320, 384), (1, 3, 320, 384), (1, 1, 1024, 1024), (1, 1, 2048, 2048)]
if os.environ.get("DRY_SHORT") == "1":  # dry run: one sharded and one interleaved shape
    SHARDED, INTERLEAVED = SHARDED[:1], INTERLEAVED[1:2]
STRATEGY = {"height": ttnn.ShardStrategy.HEIGHT, "width": ttnn.ShardStrategy.WIDTH, "block": ttnn.ShardStrategy.BLOCK}


def act(op):
    return [ttnn.UnaryWithParam(op)]


# case -> (number of tensor inputs, call(a, b, mc))
CASES = {
    # logical_not fused into another op
    "add_post_lnot": (2, lambda a, b, mc: ttnn.add(a, b, activations=act(U.LOGICAL_NOT_UNARY), memory_config=mc)),
    "add_lhs_lnot": (2, lambda a, b, mc: ttnn.add(a, b, input_tensor_a_activations=act(U.LOGICAL_NOT_UNARY), memory_config=mc)),
    "mul_post_lnot": (2, lambda a, b, mc: ttnn.multiply(a, b, activations=act(U.LOGICAL_NOT_UNARY), memory_config=mc)),
    "chain_abs_lnot": (1, lambda a, b, mc: ttnn.unary_chain(a, act(U.ABS) + act(U.LOGICAL_NOT_UNARY), memory_config=mc)),
    # *z_tile through binary_ng's comparisons (FPU subtract, then *z_tile), tensor-tensor and tensor-scalar
    **{op: (2, (lambda o: lambda a, b, mc: getattr(ttnn, o)(a, b, memory_config=mc))(op)) for op in ("eq", "ne", "gt", "ge", "lt", "le")},
    **{f"{op}_scalar": (1, (lambda o: lambda a, b, mc: getattr(ttnn, o)(a, 0.25, memory_config=mc))(op)) for op in ("eq", "ne", "gt", "ge", "lt", "le")},
    # *z_tile as unary ops
    **{op: (1, (lambda o: lambda a, b, mc: getattr(ttnn, o)(a, memory_config=mc))(op)) for op in ("eqz", "nez", "gtz", "gez", "ltz", "lez")},
    # *z_tile fused into another op
    "add_post_gtz": (2, lambda a, b, mc: ttnn.add(a, b, activations=act(U.GTZ), memory_config=mc)),
    "add_post_eqz": (2, lambda a, b, mc: ttnn.add(a, b, activations=act(U.EQZ), memory_config=mc)),
    "add_lhs_nez": (2, lambda a, b, mc: ttnn.add(a, b, input_tensor_a_activations=act(U.NEZ), memory_config=mc)),
    "chain_abs_eqz": (1, lambda a, b, mc: ttnn.unary_chain(a, act(U.ABS) + act(U.EQZ), memory_config=mc)),
    # sign fused into another op: binary_ng post-activation and lhs activation (as reciprocal_bw uses it, tensor-scalar)
    "add_post_sign": (2, lambda a, b, mc: ttnn.add(a, b, activations=act(U.SIGN), memory_config=mc)),
    "mul_lhs_sign": (2, lambda a, b, mc: ttnn.multiply(a, b, input_tensor_a_activations=act(U.SIGN), memory_config=mc)),
    "mul_scalar_lhs_sign": (1, lambda a, b, mc: ttnn.multiply(a, -2.0, input_tensor_a_activations=act(U.SIGN), memory_config=mc)),
    # sign at the end of a unary chain
    "chain_neg_sign": (1, lambda a, b, mc: ttnn.unary_chain(a, act(U.NEG) + act(U.SIGN), memory_config=mc)),
}


def host_tensor(shape, dtype_name, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype_name in ("int32", "uint32", "uint16"):
        x = torch.randint(0 if dtype_name.startswith("u") else -1000, 1000, shape, dtype=torch.int32, generator=g)
    else:
        x = torch.randn(shape, generator=g)
    x.view(-1)[::3] = 0
    return x


def measure(device, fn):
    for _ in range(WARMUP):
        fn().deallocate()
    ttnn.synchronize_device(device)
    if probe:
        return [0.0]
    ttnn.ReadDeviceProfiler(device)
    ttnn.get_latest_programs_perf_data()
    durations = []
    for _ in range(READS):
        for _ in range(CALLS):
            fn().deallocate()
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        data = ttnn.get_latest_programs_perf_data()
        got = [p.program_analyses_results[KEY].duration for progs in data.values() for p in progs if KEY in p.program_analyses_results]
        assert len(got) == CALLS, f"expected {CALLS} programs, got {len(got)}"
        durations += got
    return durations


results = {}
device = ttnn.open_device(device_id=0)
try:
    for case, dt in combos:
        n_in, call = CASES[case]
        tdtype = getattr(ttnn, dt)
        configs = []
        if not probe:
            for h, w, strat, gy, gx in SHARDED:
                shape = (1, 1, h, w)
                mc = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=gy, x=gx), STRATEGY[strat], ttnn.ShardOrientation.ROW_MAJOR)
                configs.append((f"sharded|1x1x{h}x{w}|{strat}|{gy * gx}", shape, mc))
        for shape in (INTERLEAVED if not probe else INTERLEAVED[3:4]):
            for mem_name, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
                configs.append((f"interleaved|{'x'.join(map(str, shape))}|{mem_name}", shape, mc))
        for cname, shape, mc in configs:
            name = f"{case}:{dt}|{cname}"
            try:
                ta = ttnn.from_torch(host_tensor(shape, dt, 7), dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
                tb = ttnn.from_torch(host_tensor(shape, dt, 8), dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc) if n_in == 2 else None
                d = measure(device, lambda: call(ta, tb, mc))
            except Exception as e:  # noqa: BLE001 -- a combination ttnn rejects is recorded, not fatal
                print(f"{name}: REJECTED {str(e).splitlines()[0][:200]}", flush=True)
                results[name] = {"rejected": str(e).splitlines()[0][:300]}
                break
            results[name] = {"median": statistics.median(d), "all": d}
            print(f"{name}: {statistics.median(d):.0f}", flush=True)
            ta.deallocate()
            if tb is not None:
                tb.deallocate()
finally:
    ttnn.close_device(device)
json.dump(results, open(out_file, "w"), indent=1)
