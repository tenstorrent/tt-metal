# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""fz_mhc one-chip microbench (1x1 mesh): the fused mHC front (mixes + collapse + norm; attention side with the layer's comb defer, FFN
side with emit_rm) per arm, with kf_tail's FPF weight state emulated as the served round leaves it. Outputs compared bit for bit with the
first arm (the 0.29.1 front), traced us per call.

Env: MHCP_OUT (json dir), MHCP_T (token rows, default 4,6,8,12,16,24), MHCP_ARMS (default fpf,fz), MHCP_N (calls per trace, 20),
MHCP_REPS (timed replays, 7), MHCP_SEEDS (data seeds per T, default 2), MHCP_SIM=1 (ttsim: no trace, bits only), MHCP_STRESS=n
(n rounds of both fronts per later arm, each output compared with the first arm's).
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
STRESS = int(os.environ.get("MHCP_STRESS", "0"))  # rounds of the stress loop per arm after the first (0 = off)

_FPF = {
    "DSV41_KF_TAIL_FPF": "1",
    "_fpf": "1",
}  # weights already in L1 as kf_tail's FPF leaves them (emulated, see _fpf_install)
_FZ = {**_FPF, "DSV41_FZMHC": "1"}
ARMS = {
    "fpf": dict(_FPF),
    "fz": dict(_FZ),
    "fz_nogs": {**_FZ, "DSV41_FZMHC_GS": "0"},
    "fz_noxs": {**_FZ, "DSV41_FZMHC_XS": "0"},
    "fz_gs": {**_FZ, "DSV41_FZMHC_XS": "0", "DSV41_FZMHC_AE": "0"},
    "fz_g3": {**_FZ, "DSV41_FZMHC_GS_G": "3"},
    "fz_b": {**_FZ, "DSV41_FZMHC_XS": "0", "DSV41_FZMHC_AE": "0", "DSV41_FZMHC_GS": "0"},
    "fz_ae": {**_FZ, "DSV41_FZMHC_XS": "0", "DSV41_FZMHC_GS": "0"},
    "fz_xs": {**_FZ, "DSV41_FZMHC_AE": "0", "DSV41_FZMHC_GS": "0"},
    "nofpf": {},
    "fz_nofpf": {"DSV41_FZMHC": "1"},
    "mhc24": {"DSV41_FZMHC": "1", "DSV41_RFD_MHC24": "1"},
    "mhc24_fpf": {**_FZ, "DSV41_RFD_MHC24": "1"},
}
MHC_ARMS = [a for a in os.environ.get("MHCP_ARMS", "fpf,fz").split(",") if a]
_KEYS = sorted({k for d in ARMS.values() for k in d if not k.startswith("_")})
_BASE_ENV = {k: os.environ.get(k) for k in _KEYS}


def _log(m):
    print(m, flush=True)


def set_arm(name):
    for k, v in _BASE_ENV.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    if name is not None:
        os.environ.update({k: v for k, v in ARMS[name].items() if not k.startswith("_")})


_FPF_STATE = {}


def _fpf_install(md, m, T):
    """kf_tail's FPF state for the front at T rows: the job's weight blocks already in an L1 buffer on each of its cores (same layout
    and address as the call_post prefetch leaves it), handed to every front call and kept (the stock path frees it after one program).
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

    if "take" not in _FPF_STATE:
        _FPF_STATE.update(take=kft_fpf.take, dealloc=ttnn.deallocate, bufs={})
    st = _FPF_STATE
    os.environ["DSV41_KF_TAIL_FPF"] = "1"
    job = kft_fpf.front_job(m, T)
    assert job is not None, "FPF job not available in this env"
    cores = sorted(job["bases"], key=lambda c: (c[1], c[0]))
    key = tuple(cores)
    if key not in st["bufs"]:
        rows = job["count"] * 32
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_merged(cores), [rows, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        hw = ttnn.to_torch(job["src"]).float().reshape(-1, rows, 32)  # block r = rows of core r of the column ranges
        host_w = torch.cat([hw[job["bases"][c] // job["count"]] for c in cores], 0)
        st["bufs"][key] = ttnn.from_torch(
            host_w, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=mc
        )
    buf, src = st["bufs"][key], job["src"]
    held = set(id(b) for b in st["bufs"].values())
    kft_fpf.take = lambda md_, kind, s_: buf if kind == "front" and s_ is src else None
    ttnn.deallocate = lambda t, *a, **k: None if id(t) in held else st["dealloc"](t, *a, **k)


def _fpf_remove():
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

    if "take" in _FPF_STATE:
        kft_fpf.take = _FPF_STATE["take"]
        ttnn.deallocate = _FPF_STATE["dealloc"]


def _merged(cores):
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

    return _merged_set(cores)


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
        hd = [_data(T, s) for s in range(SEEDS)]
        datas = [(up(md, x), up(md, p)) for x, p in hd]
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
            try:
                set_arm(arm)
                if ARMS[arm].get("_fpf"):
                    _fpf_install(md, m, T)
                else:
                    _fpf_remove()
                dsel = datas
                bits = []
                for si, (x, p) in enumerate(dsel):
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
                                {"ref": refs[si], "arm": outs, "bad": bad},
                                os.path.join(OUT, f"diff_T{T}_{arm}_s{si}.pt"),
                            )
                r = {"defer": CD.enabled(T), "bits": bits}
                if STRESS and refs and arm != MHC_ARMS[0]:
                    # stress loop: STRESS rounds of both fronts on alternating seeds, every output compared with the first arm's
                    bad_n = 0
                    for it in range(STRESS):
                        si = it % len(dsel)
                        cur["x"], cur["p"] = dsel[si]
                        (pre, post, comb), h, rm = ffn()
                        outs = [host(t) for t in (pre, post, comb, h, rm)]
                        (pre, post, comb), h = attn()
                        outs += [host(t) for t in (pre, post, comb, h)]
                        bad_n += any(not torch.equal(a, b) for a, b in zip(refs[si], outs))
                    r["stress"] = {"rounds": STRESS, "mismatches": bad_n}
                if not SIM:
                    cur["x"], cur["p"] = dsel[0]
                    r["attn_front_us"] = traced_us(md, attn)
                    r["ffn_front_rm_us"] = traced_us(md, ffn)
                res.setdefault("mhc", {}).setdefault(str(T), {})[arm] = r
                _log(f"MHCP T={T} arm={arm} {json.dumps(r)}")
            except Exception as e:  # noqa: BLE001  (one arm failing must not lose the others)
                res.setdefault("mhc", {}).setdefault(str(T), {})[arm] = {"error": repr(e)[:400]}
                _log(f"MHCP T={T} arm={arm} ERROR {e!r}")
            json.dump(res, open(os.path.join(OUT, "fzmhc_one.json"), "w"), indent=1, default=str)
        set_arm(None)
        _fpf_remove()


@torch.no_grad()
def test_fzmhc_one():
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
        json.dump(res, open(os.path.join(OUT, "fzmhc_one.json"), "w"), indent=1, default=str)
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    test_fzmhc_one()
