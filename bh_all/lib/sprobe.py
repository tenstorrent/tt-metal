# Kernel time of the sign fused configs around the one Blackhole measured +7.1% (mul_scalar_lhs_sign, bfloat16,
# 2048x2048 in DRAM), per call and per core timer group, from the raw device log (as lib/kspan.py).
#   sprobe.py <out.json>     Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
#                            TT_METAL_PROFILER_CPP_POST_PROCESS=1, TT_METAL_PROFILER_DIR set, dumping to files on.
import json
import os
import statistics
import sys
import time

import torch
import ttnn

import kspan

KEY = "DEVICE KERNEL DURATION [ns]"
CALLS, READS, WARMUP = 10, 10, 2  # 100 timed calls per config
U = ttnn.UnaryOpType


def act(op):
    return [ttnn.UnaryWithParam(op)]


CASES = {  # as lib/fperf.py
    "mul_scalar_lhs_sign": (1, lambda a, b, mc: ttnn.multiply(a, -2.0, input_tensor_a_activations=act(U.SIGN), memory_config=mc)),
    "add_post_sign": (2, lambda a, b, mc: ttnn.add(a, b, activations=act(U.SIGN), memory_config=mc)),
    "chain_neg_sign": (1, lambda a, b, mc: ttnn.unary_chain(a, act(U.NEG) + act(U.SIGN), memory_config=mc)),
}
CONFIGS = [  # (case, shape, memory); the first is the +7.1% config
    ("mul_scalar_lhs_sign", (1, 1, 2048, 2048), "dram"),
    ("mul_scalar_lhs_sign", (1, 1, 2048, 2048), "l1"),
    ("mul_scalar_lhs_sign", (1, 1, 1024, 1024), "dram"),
    ("add_post_sign", (1, 1, 2048, 2048), "dram"),
    ("chain_neg_sign", (1, 1, 2048, 2048), "dram"),
]
MEM = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}


def host_tensor(shape, seed):  # as lib/fperf.py, bfloat16
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    x.view(-1)[::3] = 0
    return x


def groups(marks, mhz):
    """Timer groups of one program, as kspan._span_cycles splits them, with what each holds."""
    pts = sorted((s, e if e is not None else s, k) for k, (s, e) in marks.items() if s is not None)
    gs, cur = [], [pts[0]]
    for prev, p in zip(pts, pts[1:]):
        if p[0] - prev[0] > kspan.GAP_CYCLES:
            gs.append(cur)
            cur = []
        cur.append(p)
    gs.append(cur)
    out = []
    for g in gs:
        start, end = min(s for s, _, _ in g), max(e for _, e, _ in g)
        last = max(g, key=lambda t: t[1])[2]
        xs = sorted({k[0] for _, _, k in g})
        out.append({"cores": len({(k[0], k[1]) for _, _, k in g}), "x": f"{xs[0]}-{xs[-1]}",
                    "ns": (end - start) * 1000.0 / mhz, "last": last[2]})
    return out


def read_calls(data):
    progs = [p for ps in data.values() for p in ps if KEY in p.program_analyses_results]
    path = kspan._log_path()
    for _ in range(100):
        if os.path.exists(path):
            break
        time.sleep(0.05)
    mhz, per_run = kspan._read(path)
    os.remove(path)
    calls = []
    for p in progs:
        g = groups(per_run[p.program_execution_uid.runtime_id], mhz)
        total = max(x["ns"] for x in g)
        kspan._check(0 < total < kspan.SANE_NS, f"kspan: kernel time {total:.0f} ns is not plausible")
        calls.append({"total": total, "groups": g})
    return calls


results = {}
device = ttnn.open_device(device_id=0)
try:
    for case, shape, mem in CONFIGS:
        n_in, call = CASES[case]
        mc = MEM[mem]
        name = f"{case}:bfloat16|interleaved|{'x'.join(map(str, shape))}|{mem}"
        ta = ttnn.from_torch(host_tensor(shape, 7), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
        tb = ttnn.from_torch(host_tensor(shape, 8), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc) if n_in == 2 else None
        for _ in range(WARMUP):
            call(ta, tb, mc).deallocate()
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        ttnn.get_latest_programs_perf_data()
        os.path.exists(kspan._log_path()) and os.remove(kspan._log_path())
        calls = []
        for _ in range(READS):
            for _ in range(CALLS):
                call(ta, tb, mc).deallocate()
            ttnn.synchronize_device(device)
            ttnn.ReadDeviceProfiler(device)
            got = read_calls(ttnn.get_latest_programs_perf_data())
            assert len(got) == CALLS, f"expected {CALLS} programs, got {len(got)}"
            calls += got
        results[name] = calls
        print(f"{name}: median {statistics.median(c['total'] for c in calls):.0f} ns", flush=True)
        ta.deallocate()
        if tb is not None:
            tb.deallocate()
finally:
    ttnn.close_device(device)
json.dump(results, open(sys.argv[1], "w"))
