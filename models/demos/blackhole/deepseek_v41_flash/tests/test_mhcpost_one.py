# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""mhcpost one-chip microbench (1x1 mesh): the fused mHC front (mixes + collapse + norm, attention side with the layer's comb defer,
FFN side with emit_rm) per lever arm: outputs compared bit for bit with the base arm, traced us per call.

Env: MHCP_OUT (json dir), MHCP_T (token rows, default 4,6,8,12,16,24), MHCP_ARMS (default every arm), MHCP_N (calls per trace, 20),
MHCP_REPS (timed replays, 7), MHCP_SEEDS (data seeds per T, default 2), MHCP_SIM=1 (ttsim: no trace, bits only).
The catalog env of the served B is expected in the process env (the job passes it). With TT_METAL_DEVICE_PROFILER=1 the profiler
is read after every timed arm.
"""
import json
import os
import time

import torch

import ttnn

D = 5120
OUT = os.environ.get("MHCP_OUT", "/tmp")
Ts = [int(v) for v in os.environ.get("MHCP_T", "4,6,8,12,16,24").split(",") if v]
N = int(os.environ.get("MHCP_N", "20"))
REPS = int(os.environ.get("MHCP_REPS", "7"))
SEEDS = int(os.environ.get("MHCP_SEEDS", "2"))
SIM = os.environ.get("MHCP_SIM") == "1"
PROF = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"

ARMS = {
    "base": {},
    "xch1": {"DSV41_MHCPOST_XCH": "1"},
    "xch2": {"DSV41_MHCPOST_XCH": "2"},
    "sfr": {"DSV41_MHCPOST_SFR": "1"},
    "cnc": {"DSV41_MHCPOST_CNC": "1"},
    "rmu": {"DSV41_MHCPOST_RMU": "1"},
    "all1": {"DSV41_MHCPOST_XCH": "1", "DSV41_MHCPOST_SFR": "1", "DSV41_MHCPOST_CNC": "1", "DSV41_MHCPOST_RMU": "1"},
    "all2": {"DSV41_MHCPOST_XCH": "2", "DSV41_MHCPOST_SFR": "1", "DSV41_MHCPOST_CNC": "1", "DSV41_MHCPOST_RMU": "1"},
    # the comb Sinkhorn deferred at T=16 too (stock DEFER_MAX is 12); the deferred job runs as its own program here (flush)
    "dfr16": {"DSV41_MHC_COMB_DEFER_MAX": "16"},
    "all1d": {
        "DSV41_MHCPOST_XCH": "1",
        "DSV41_MHCPOST_SFR": "1",
        "DSV41_MHCPOST_CNC": "1",
        "DSV41_MHCPOST_RMU": "1",
        "DSV41_MHC_COMB_DEFER_MAX": "16",
    },
}
MHC_ARMS = [a for a in os.environ.get("MHCP_ARMS", ",".join(ARMS)).split(",") if a]
_KEYS = sorted({k for d in ARMS.values() for k in d})
_BASE_ENV = {k: os.environ.get(k) for k in _KEYS}


def _log(m):
    print(m, flush=True)


def set_arm(name):
    for k, v in _BASE_ENV.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    os.environ.update(ARMS[name])


def traced_us(md, fn, n=N, reps=REPS):
    """median and min us per call of fn over `reps` replays of a trace of n calls (host wall / n, blocking replays)"""
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.synchronize_device(md)
    for _ in range(2):
        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) / n * 1e6)
    ttnn.release_trace(md, tid)
    if PROF:
        ttnn.ReadDeviceProfiler(md)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def up(md, t, dt=ttnn.float32):
    return ttnn.from_torch(
        t.contiguous(), device=md, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def host(t):
    return ttnn.to_torch(t).float() if t is not None else None


def _data(T, seed):
    """stream rows with a shared component and per-stream spread over a few decades (sums of squares that use all fp32 bits)"""
    g = torch.Generator().manual_seed(1000 * T + seed)
    scale = torch.exp(torch.randn(T, 1, 4, 1, generator=g) * 1.5)
    x = (torch.randn(T, 1, 4, D, generator=g) + 0.3 * torch.randn(T, 1, 1, D, generator=g)) * scale
    pre_in = torch.rand(T, 1, 1, 4, generator=g)
    return x, pre_in


def part_mhc(md, res):
    from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC

    torch.manual_seed(1)
    m = DSV41MHC(md, torch.randn(24, 4 * D) * 0.02, torch.randn(24) * 0.3, torch.tensor([0.4, 0.3, 0.5]))
    w = up(md, torch.rand(1, 1, 1, D) + 0.5)
    for T in Ts:
        if not m.pre_fused_ok(T):
            _log(f"MHCP T={T} not fused-front (skipped)")
            continue
        datas = [(up(md, x), up(md, p)) for x, p in (_data(T, s) for s in range(SEEDS))]
        cur = {}

        def attn():
            o = m.mixes_collapse(cur["x"], cur["p"], w, 1e-20, defer=CD.enabled(T))
            CD.flush(md)
            return o

        def ffn():
            o = m.mixes_collapse(cur["x"], cur["p"], w, 1e-20, emit_rm=True, defer=CD.enabled(T))
            CD.flush(md)
            return o

        refs = {}
        for arm in MHC_ARMS:
            set_arm(arm)
            bits = []
            for si, (x, p) in enumerate(datas):
                cur["x"], cur["p"] = x, p
                (pre, post, comb), h, rm = ffn()
                outs = [host(t) for t in (pre, post, comb, h, rm)]
                (pre, post, comb), h = attn()
                outs += [host(t) for t in (pre, post, comb, h)]
                if si not in refs:
                    refs[si] = outs
                    bits.append("ref")
                else:
                    bad = [i for i, (a, b) in enumerate(zip(refs[si], outs)) if not torch.equal(a, b)]
                    bits.append("BITEXACT" if not bad else f"DIFF{bad}")
                    if bad and os.environ.get("MHCP_DUMP") == "1":
                        torch.save(
                            {"ref": refs[si], "arm": outs, "bad": bad}, os.path.join(OUT, f"diff_T{T}_{arm}_s{si}.pt")
                        )
            r = {"defer": CD.enabled(T), "bits": bits}
            if not SIM:
                cur["x"], cur["p"] = datas[0]
                r["attn_front_us"] = traced_us(md, attn)
                r["ffn_front_rm_us"] = traced_us(md, ffn)
            res.setdefault("mhc", {}).setdefault(str(T), {})[arm] = r
            _log(f"MHCP T={T} arm={arm} {json.dumps(r)}")
        set_arm("base")


@torch.no_grad()
def test_mhcpost_one():
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384, trace_region_size=0 if SIM else 200_000_000)
    res = {
        "Ts": Ts,
        "N": N,
        "REPS": REPS,
        "SEEDS": SEEDS,
        "sim": SIM,
        "prof": PROF,
        "arms": MHC_ARMS,
        "env": {k: v for k, v in os.environ.items() if k.startswith("DSV41_")},
    }
    try:
        part_mhc(md, res)
    finally:
        json.dump(res, open(os.path.join(OUT, "mhcp_one.json"), "w"), indent=1, default=str)
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    test_mhcpost_one()
