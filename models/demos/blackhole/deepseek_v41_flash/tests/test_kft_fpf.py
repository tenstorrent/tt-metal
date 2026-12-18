# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kf_tail FPF (DSV41_KF_TAIL_FPF), full 4x8 mesh: the next mHC front's weight stream inside the fused-tail program, against stock.

Per T (KFT_T, default 4,8,12,16; odd T runs padded to 8 in the model) the pair [fused-tail call_post -> mHC front of the new stream (mixes + collapse + norm, rm, comb deferred
like production)] runs stock and with the prefetch: the new stream and the front's pre / post / comb / h / rm are compared bit for bit on every
chip, then both pairs are timed traced (KFT_ALT alternations). KFTFPF lines + KFT_OUT/kft_fpf.json. KFT_TAR=1 runs the MoE-side form (the MoE
tail inside the call_post too, DSV41_KF_TAIL_TAILAR) for both arms.
"""

import json
import os
import statistics
import time

for _k, _v in (
    ("DSV41_FUSE_TAIL", "1"),
    ("DSV41_FUSE_TAIL_SMALL", "1"),
    ("DSV41_FUSE_TAIL_T16", "1"),
    ("DSV41_FT_ER_FAST", "1"),
    ("DSV41_FT_RED_FAST", "2"),
    ("DSV41_MHC_LANEPAR", "1"),
    ("DSV41_MHC_PAR_SINKHORN", "1"),
    ("DSV41_MHC_PRE16", "1"),
    ("DSV41_MHC_PRE24", "1"),
    ("DSV41_MHC_H_L1", "both"),
    ("DSV41_MHC_EXPAND_VALID", "1"),
    ("DSV41_MHC_COMB_DEFER", "1"),
    ("DSV41_MHC_X2LITE", "1"),
    ("DSV41_MOE_TAIL_V2", "1"),
    ("DSV41_TAIL_CORES", "40"),
    ("DSV41_TAIL_FOLD", "1"),
    ("DSV41_TAIL_TILIZE", "1"),
):
    os.environ.setdefault(_k, _v)

os.environ.setdefault("DSV41_KF_TAIL_L1PROBE", os.path.join(os.environ.get("KFT_OUT", "/tmp/kft"), "l1probe_fpf.json"))

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_kft_tar import _inputs  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import kft_l1probe  # noqa: E402,F401
from models.demos.blackhole.deepseek_v41_flash.tt import mhc_stream_pool  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import make_col_tensor  # noqa: E402

D = 5120
OUT = os.environ.get("KFT_OUT", "/tmp/kft")
N = int(os.environ.get("KFT_N", "10"))
R = int(os.environ.get("KFT_R", "10"))
ALT = int(os.environ.get("KFT_ALT", "3"))


@pytest.fixture(scope="module")
def mesh_device():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    md = ttnn.open_mesh_device(ttnn.MeshShape(4, 8), l1_small_size=16384, trace_region_size=200000000)
    yield md
    ttnn.close_mesh_device(md)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _host(t):
    return [ttnn.to_torch(d).contiguous() for d in ttnn.get_device_tensors(t)]


def _same(a, b):
    return all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a, b))


def _wall(md, fn):
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    try:
        for _ in range(N):
            fn()
    finally:
        ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    ws = []
    for _ in range(R):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ws.append((time.perf_counter() - t0) / N * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(ws)


@pytest.mark.timeout(3000)
@torch.no_grad()
def test_kft_fpf(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    tar = os.environ.get("KFT_TAR") == "1"
    os.environ["DSV41_KF_TAIL_TAILAR"] = "1" if tar else "0"
    os.environ["DSV41_KF_TAIL_FPF"] = "1"
    torch.manual_seed(5)
    m = DSV41MHC(md, torch.randn(24, 4 * D) * 0.02, torch.randn(24) * 0.3, torch.tensor([0.4, 0.3, 0.5]))
    for T in (4, 8, 12, 16):
        kft_fpf.front_job(m, T)  # the plans' weight uploads, outside any trace
    rep = ttnn.ReplicateTensorToMesh(md)
    up = lambda t: ttnn.from_torch(  # noqa: E731
        t.contiguous(),
        device=md,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    w = up(torch.rand(1, 1, 1, D) + 0.5)
    col = make_col_tensor(md)
    ar = FT.shared(md)
    res, ok = {}, True
    for T in [int(t) for t in os.environ.get("KFT_T", "4,8,12,16").split(",") if t]:
        tin, x, post, cmix = _inputs(md, T, 200 + T)
        tail = dict(tin, col=col) if tar else None
        pre_in = up(torch.rand(T, 1, 1, 4))
        part = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
        if not tar:  # a real partial for the plain call_post
            from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import moe_tail

            ttnn.deallocate(part)
            part = moe_tail(tin["combine"], tin["scores"], tin["indices"], tin["mapping"], col, fold=tin["fold"])
        arms = ("stock", "fpf", "fpf1")  # fpf1: DSV41_KF_TAIL_PF_FIRST (the prefetch before the expand's x reads)
        bufs = {a: mhc_stream_pool.get(md, T, D, "kft", a) for a in arms}

        def pair(arm):
            os.environ["DSV41_KF_TAIL_PF_FIRST"] = "1" if arm == "fpf1" else "0"
            pf = [kft_fpf.front_job(m, T)] if arm != "stock" else None
            ar.call_post(part, x, cmix, post, bufs[arm], tail=tail, pf=pf)
            o = m.mixes_collapse(bufs[arm], pre_in, w, 1e-20, emit_rm=True, defer=CD.enabled(T))
            CD.flush(md)
            return o

        outs = {}
        for a in arms:
            o = pair(a)
            ttnn.synchronize_device(md)
            outs[a] = [_host(bufs[a])] + [_host(t) for t in (o[0][0], o[0][1], o[0][2], o[1], o[2])]
        names = ("x_new", "pre", "post", "comb", "h", "rm")
        bits = {a: {n: _same(x_, y_) for n, x_, y_ in zip(names, outs["stock"], outs[a])} for a in arms[1:]}
        r = dict(T=T, tar=tar, bits=bits)
        ok &= all(all(b.values()) for b in bits.values())
        if os.environ.get("KFT_PROF") == "1":
            # device profiler: each arm's pair captured as a trace and replayed 3 times back to back (zones of the last replay are the
            # digest's); stock first, then fpf (kft_tail drivers/zones_pair.py)
            ttnn.ReadDeviceProfiler(md)
            for a in arms:
                pair(a)
                ttnn.synchronize_device(md)
                tid = ttnn.begin_trace_capture(md, cq_id=0)
                pair(a)
                ttnn.end_trace_capture(md, tid, cq_id=0)
                for _ in range(3):
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
                ttnn.release_trace(md, tid)
                ttnn.ReadDeviceProfiler(md)
                print(f"KFTFPF_PROF T={T} arm={a} done", flush=True)
            res[f"T{T}"] = r
            print("KFTFPF " + json.dumps(r), flush=True)
            ttnn.deallocate(part)
            continue
        walls = {a: [] for a in arms}
        for _ in range(ALT):
            for a in walls:
                walls[a].append(_wall(md, lambda: pair(a)))
        r.update({f"{a}_us": round(statistics.median(v), 2) for a, v in walls.items()})
        r["saving_us"] = round(r["stock_us"] - r["fpf_us"], 2)
        r["saving1_us"] = round(r["stock_us"] - r["fpf1_us"], 2)
        r["walls"] = {a: [round(v, 2) for v in w_] for a, w_ in walls.items()}
        res[f"T{T}"] = r
        print("KFTFPF " + json.dumps(r), flush=True)
        ttnn.deallocate(part)
    json.dump(res, open(os.path.join(OUT, f"kft_fpf{'_tar' if tar else ''}.json"), "w"), indent=1)
    print("KFTFPF_DONE ok=" + str(ok), flush=True)
    assert ok


@pytest.mark.timeout(3000)
@torch.no_grad()
def test_kft_fpf_tar(mesh_device):
    """the same with the MoE tail inside the call_post (TAR + FPF, the MoE-side form)"""
    os.environ["KFT_TAR"] = "1"
    try:
        test_kft_fpf(mesh_device)
    finally:
        os.environ.pop("KFT_TAR", None)
