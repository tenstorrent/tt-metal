# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_RFL_RPF24, full 4x8 mesh: [attention call_post at T 17..24 -> one-program router (T24_S = ROUTER_S, chained split-K)].
Arms (every one with the T 17..24 call_post prefetch path, DSV41_RFL_CP24PF=1):
  stock     : no router prefetch, the stock T > 16 router (router_fused on the 12 x S rectangle, weights from DRAM);
  rpf24     : the call_post prefetches the router's weights into L1 on the 'wide' cores, the router reads them there;
  rpf24_one : rpf24 with DSV41_RFL_CP24ONE=1 (call_post as one program).
Router weights / ids of every arm against stock, every chip, bit for bit; then traced us per chain (RPF24_ALT alternations).
RPF24 lines.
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
    ("DSV41_ROUTER", "fused2"),
    ("DSV41_ROUTER_S", "5"),
    ("DSV41_ROUTER_T24_S", "5"),
    ("DSV41_ROUTER_T24_CHAIN", "1"),
    ("DSV41_FZTAIL_RPFS", "1"),
    ("DSV41_RFL_CP24PF", "1"),
):
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_fuse_tail_ar import make_part  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_kft_one import _make_gate  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import mhc_stream_pool  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import router_mm as RM  # noqa: E402

D = 5120
N = int(os.environ.get("RPF24_N", "10"))
R = int(os.environ.get("RPF24_R", "10"))
ALT = int(os.environ.get("RPF24_ALT", "3"))
ARMS = {
    "stock": {"DSV41_RFL_RPF24": "0", "DSV41_RFL_CP24ONE": "0"},
    "rpf24": {"DSV41_RFL_RPF24": "1", "DSV41_RFL_CP24ONE": "0"},
    "rpf24_one": {"DSV41_RFL_RPF24": "1", "DSV41_RFL_CP24ONE": "1"},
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
def test_rflat_rpf24(mesh_device):
    md = mesh_device
    torch.manual_seed(5)
    rep = ttnn.ReplicateTensorToMesh(md)
    up = lambda t, dt=ttnn.float32: ttnn.from_torch(  # noqa: E731
        t.contiguous(),
        device=md,
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    os.environ["DSV41_RFL_CP24ONE"] = "1"  # (the AR's buffer sizes for the one-program arm, set at its construction)
    assert FT.cp24one(), "DSV41_FT_RED_FAST=2 and fp32 reducer adds needed"
    ar = FT.shared(md)
    _, part = make_part(md, 3)
    res, ok = {}, True
    for T in [int(t) for t in os.environ.get("RPF24_T", "24,20,17").split(",") if t]:
        gate = _make_gate(md, T)
        os.environ.update(ARMS["rpf24"])
        assert gate.rpf24_job(T) is not None, "rpf24_job refused"
        g = torch.Generator().manual_seed(300 + T)
        x = up(torch.randn(T, 1, 4, D, generator=g))
        post = up(torch.rand(T, 1, 4, 1, generator=g) * 2)
        cmix = up(torch.rand(T, 1, 4, 4, generator=g))
        h = up(torch.randn(1, 1, T, D, generator=g), ttnn.bfloat16)
        bufs = {a: mhc_stream_pool.get(md, T, D, "rpf24", a) for a in ARMS}
        taken = {}

        def chain(arm):
            os.environ.update(ARMS[arm])
            job = gate.rpf24_job(T)
            if job is not None:
                gate._fzt_outs = RM.router_outputs(md, T, gate.k)
            ar.call_post(part, x, cmix, post, bufs[arm], pf=[None, job])
            armed = (id(md), "router") in kft_fpf._ARMED
            rw, ri = gate.forward(h)
            taken[arm] = (job is not None, armed, (id(md), "router") not in kft_fpf._ARMED)
            kft_fpf.release(md, "router")
            return rw, ri

        outs = {}
        for a in ARMS:
            rw, ri = chain(a)
            ttnn.synchronize_device(md)
            outs[a] = (_host(rw), _host(ri), _host(bufs[a]))
            ttnn.deallocate(rw)
            ttnn.deallocate(ri)
        r = dict(T=T, taken={a: list(v) for a, v in taken.items()}, bits={})
        for a in ("rpf24", "rpf24_one"):
            b = dict(
                router_w=_same(outs["stock"][0], outs[a][0]),
                router_id=_same(outs["stock"][1], outs[a][1]),
                x_new=_same(outs["stock"][2], outs[a][2]),
            )
            r["bits"][a] = b
            ok &= all(b.values()) and all(taken[a])

        def loop(a):
            rw, ri = chain(a)
            ttnn.deallocate(rw)
            ttnn.deallocate(ri)

        walls = {a: [] for a in ARMS}
        for _ in range(ALT):
            for a in ARMS:
                walls[a].append(_wall(md, lambda: loop(a)))
        r.update({f"{a}_us": round(statistics.median(v), 2) for a, v in walls.items()})
        r["walls"] = {a: [round(v, 2) for v in w_] for a, w_ in walls.items()}
        res[f"T{T}"] = r
        print("RPF24 " + json.dumps(r), flush=True)
    print("RPF24_DONE ok=" + str(ok), flush=True)
    assert ok
