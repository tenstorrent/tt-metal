# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kf_tail FPF + RPF (DSV41_KF_TAIL_FPF / _RPF), full 4x8 mesh: the attention side of a decode layer's FFN half,
[attention call_post -> FFN mHC front (emit_rm, comb deferred) -> router + shared expert (one program)], three arms:
  stock   : no prefetch;
  fpf     : the call_post prefetches the front's weights;
  fpf_rpf : the call_post prefetches the front's and the router's weights.
DSV41_ROUTER_LAYOUT=wide (router cores on rows 0..6, clear of the fused tail's reducer / comm cores) in every arm, plus a timing-only arm
'stock_lo' at the deployed wide_lo. Bits of every arm against stock on every chip: new stream, pre / post / comb / h / rm, router weights / ids,
shared partial rows < T. Then traced us per chain, KFT_ALT alternations. KFTRPF lines + KFT_OUT/kft_rpf.json.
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
    ("DSV41_ROUTER", "fused2"),
    ("DSV41_ROUTER_S", "5"),
    ("DSV41_ROUTER_SHARED", "1"),
    ("DSV41_ROUTER_SHARED_SEQ", "1"),
    ("DSV41_DENSE_PLACE", "1"),
    ("DSV41_DENSE_RECT", "1"),
    ("DSV41_SKINNY_SHARED", "1"),
):
    os.environ.setdefault(_k, _v)
os.environ.setdefault("DSV41_KF_TAIL_L1PROBE", os.path.join(os.environ.get("KFT_OUT", "/tmp/kft"), "l1probe_rpf.json"))

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_fuse_tail_ar import make_part  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_kft_one import _make_gate  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import kft_l1probe  # noqa: E402,F401
from models.demos.blackhole.deepseek_v41_flash.tt import mhc_stream_pool  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared  # noqa: E402

D = 5120
OUT = os.environ.get("KFT_OUT", "/tmp/kft")
N = int(os.environ.get("KFT_N", "10"))
R = int(os.environ.get("KFT_R", "10"))
ALT = int(os.environ.get("KFT_ALT", "3"))
ARMS = {
    "stock": {"DSV41_KF_TAIL_FPF": "0", "DSV41_KF_TAIL_RPF": "0", "DSV41_ROUTER_LAYOUT": "wide"},
    "fpf": {"DSV41_KF_TAIL_FPF": "1", "DSV41_KF_TAIL_RPF": "0", "DSV41_ROUTER_LAYOUT": "wide"},
    "fpf_rpf": {"DSV41_KF_TAIL_FPF": "1", "DSV41_KF_TAIL_RPF": "1", "DSV41_ROUTER_LAYOUT": "wide"},
    "stock_lo": {"DSV41_KF_TAIL_FPF": "0", "DSV41_KF_TAIL_RPF": "0", "DSV41_ROUTER_LAYOUT": "wide_lo"},
}


@pytest.fixture(scope="module")
def mesh_device():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    md = ttnn.open_mesh_device(ttnn.MeshShape(4, 8), l1_small_size=16384, trace_region_size=200000000)
    yield md
    ttnn.close_mesh_device(md)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _host(t):
    return [ttnn.to_torch(d).contiguous() for d in ttnn.get_device_tensors(t)]


def _same(a, b, T=None):
    for x, y in zip(a, b):
        if T is not None:
            x, y = x[..., :T, :], y[..., :T, :]
        if not torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)):
            return False
    return True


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
def test_kft_rpf(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(5)
    m = DSV41MHC(md, torch.randn(24, 4 * D) * 0.02, torch.randn(24) * 0.3, torch.tensor([0.4, 0.3, 0.5]))
    bf = lambda *s: (torch.randn(*s) * 0.03).bfloat16().float()  # noqa: E731
    sk = SkinnyShared(md, bf(1, 1, D, 2304), bf(1, 1, D, 2304), bf(1, 1, 2304, D))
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
    ar = FT.shared(md)
    _, part = make_part(md, 3)
    res, ok = {}, True
    for T in [int(t) for t in os.environ.get("KFT_T", "4,8,12,16").split(",") if t]:
        os.environ.update(ARMS["fpf_rpf"])
        gate = _make_gate(md, T)
        kft_fpf.front_job(m, T)
        kft_fpf.router_job(gate, T)  # (weight uploads outside any trace)
        g = torch.Generator().manual_seed(300 + T)
        x = up(torch.randn(T, 1, 4, D, generator=g))
        post = up(torch.rand(T, 1, 4, 1, generator=g) * 2)
        cmix = up(torch.rand(T, 1, 4, 4, generator=g))
        pre_in = up(torch.rand(T, 1, 1, 4, generator=g))
        bufs = {a: mhc_stream_pool.get(md, T, D, "kftr", a) for a in ARMS}

        def chain(arm):
            os.environ.update(ARMS[arm])
            pf = [kft_fpf.front_job(m, T), kft_fpf.router_job(gate, T)]
            ar.call_post(part, x, cmix, post, bufs[arm], pf=pf)
            o = m.mixes_collapse(bufs[arm], pre_in, w, 1e-20, emit_rm=True, defer=CD.enabled(T))
            kft_fpf.release(md, "front")
            got = RS.run(gate, sk, o[1], T)
            CD.flush(md)
            kft_fpf.release(md, "router")
            assert got is not None
            return o, got

        outs = {}
        for a in ARMS:
            o, (sp, (rw, ri)) = chain(a)
            ttnn.synchronize_device(md)
            outs[a] = [_host(bufs[a])] + [_host(t) for t in (o[0][0], o[0][1], o[0][2], o[1], o[2], rw, ri, sp)]
            for t in (sp, rw, ri):
                ttnn.deallocate(t)
        names = ("x_new", "pre", "post", "comb", "h", "rm", "router_w", "router_id", "shared")
        r = dict(T=T, bits={})
        for a in ("fpf", "fpf_rpf", "stock_lo"):
            b = {n: _same(x_, y_, T if n == "shared" else None) for n, x_, y_ in zip(names, outs["stock"], outs[a])}
            r["bits"][a] = b
            ok &= all(b.values())

        def loop(a):
            o, (sp, (rw, ri)) = chain(a)
            for t in (sp, rw, ri):
                ttnn.deallocate(t)

        walls = {a: [] for a in ARMS}
        for _ in range(ALT):
            for a in ARMS:
                walls[a].append(_wall(md, lambda: loop(a)))
        r.update({f"{a}_us": round(statistics.median(v), 2) for a, v in walls.items()})
        r["walls"] = {a: [round(v, 2) for v in w_] for a, w_ in walls.items()}
        res[f"T{T}"] = r
        print("KFTRPF " + json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(OUT, "kft_rpf.json"), "w"), indent=1)
    print("KFTRPF_DONE ok=" + str(ok), flush=True)
    assert ok
