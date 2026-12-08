# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh: the bank-streaming decode kernels (attn_front, SkinnyWoAB, SkinnyShared) with the stock bank cores vs per-chip cores
(DSV41_DENSE_PLACE, tt/bank_place.py).

Per op and row count T: the outputs of every chip with the switch off and on are compared bit for bit, and each arm's trace of DP_N back-to-back
calls is replayed DP_R times (unprofiled wall per call = the slowest chip plus launch). Results: FD_OUT/dense_place.json and DENSE_PLACE lines.
Env: DP_T (row counts, default 4,6,8,12,16; SkinnyShared only at T <= 8, its production gate), DP_OPS (af,sk,sh), DP_N (16), DP_R (5),
DP_FLAG (the switch of the off / on arms, default DSV41_DENSE_PLACE; DSV41_DENSE_RECT for the column-span launch), DP_BASE (K=V,...: set in
both arms), DP_CHAIN=1 (also time each op right after the fused mHC front (random mHC weights), as in the decode layer, where a big program before it
can hold the launch: DENSE_CHAIN lines, front + op per call).
The skinny switches are set to the catalog values (DSV41_SKINNY_CT=2, SBK1 = SBK2 = 32) unless given.
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP
from models.demos.blackhole.deepseek_v41_flash.tt.attn_front import attn_front, blaze_weight
from models.demos.blackhole.deepseek_v41_flash.tt.skinny import SkinnyWoAB
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared

OUT = os.environ.get("FD_OUT", "/tmp/dense_place")
TS = [int(t) for t in os.environ.get("DP_T", "4,6,8,12,16").split(",") if t]
OPS = os.environ.get("DP_OPS", "af,sk,sh").split(",")
N = int(os.environ.get("DP_N", "16"))
R = int(os.environ.get("DP_R", "5"))
FLAG = os.environ.get("DP_FLAG", "DSV41_DENSE_PLACE")
for _kv in [v for v in os.environ.get("DP_BASE", "").split(",") if v]:
    os.environ[_kv.partition("=")[0]] = _kv.partition("=")[2]
DIM, QL, HD, NQ = 5120, 1280, 512, 32768
for _k, _v in (("DSV41_SKINNY_CT", "2"), ("DSV41_SKINNY_SBK1", "32"), ("DSV41_SKINNY_SBK2", "32")):
    os.environ.setdefault(_k, _v)


def _bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _chips(t):
    return [ttnn.to_torch(d).contiguous() for d in ttnn.get_device_tensors(t)]


def _wall(md, fn):
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(N):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    ws = []
    for _ in range(R):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ws.append((time.perf_counter() - t0) / N * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(ws), ws


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384, "trace_region_size": 200_000_000}], indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_dense_place(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    rep = ttnn.ReplicateTensorToMesh(md)
    torch.manual_seed(5)
    cls = BP.classes(md)
    front = [(c.x, c.y) for c in BP.front_cores(md)]
    print(
        "DENSE_PLACE classes " + json.dumps([[list(map(list, k)), v] for k, v in cls]) + f" front {front}", flush=True
    )
    bf = lambda *s, sc=0.03: (torch.randn(*s) * sc).bfloat16().float()
    dev = lambda t, mc=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=mc, mesh_mapper=rep
    )
    ops = {}
    if "af" in OPS:
        w1 = blaze_weight(md, bf(1, 1, DIM, QL + HD), ttnn.bfloat8_b, None, groups=[2, 2, 2, 1])
        w2 = blaze_weight(md, bf(1, 1, QL, NQ, sc=0.05), ttnn.bfloat8_b, 3, mesh_cols=8, groups=[2] * 8)
        gam = dev(
            (1.0 + 0.2 * torch.randn(1, 1, 1, QL + HD)).expand(1, 1, 32, -1).contiguous(), ttnn.DRAM_MEMORY_CONFIG
        )

        def af(T):
            x = dev(torch.randn(1, 1, T, DIM).bfloat16().float())
            mk = lambda n: ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, T, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
            )
            qr, kv, q = mk(QL), mk(HD), mk(NQ // 8)
            run = lambda: attn_front(
                x, w1, w2, gam, qr, kv, q, stage=3, eps=1e-6, ring_tiles=320, fp32=1, x_split=1, x_mcast=0, split=1
            )
            return run, [qr, kv, q]

        ops["af"] = af
    if "sk" in OPS:
        skw = SkinnyWoAB(md, bf(4096, 8 * 1024), bf(8 * 1024, DIM))

        def sk(T):
            c = dev(torch.randn(1, 1, 32, 4608).bfloat16().float())
            part = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
            )
            return (lambda: skw(c, T, part)), [part]

        ops["sk"] = sk
    if "sh" in OPS:
        shw = SkinnyShared(md, bf(1, 1, DIM, 2304), bf(1, 1, DIM, 2304), bf(1, 1, 2304, DIM))

        def sh(T):
            h = dev(torch.randn(1, 1, T, DIM).bfloat16().float())
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
            )
            return (lambda: shw(h, T, out)), [out]

        ops["sh"] = sh

    res, ok = dict(classes=[[list(map(list, k)), v] for k, v in cls], front=front, N=N, R=R), True
    for name, make in ops.items():
        for T in [t for t in TS if name != "sh" or t <= 8]:
            run, outs = make(T)
            got, walls = {}, {}
            for arm in ("off", "on", "off2", "on2"):
                os.environ[FLAG] = "1" if arm.startswith("on") else "0"
                run()
                ttnn.synchronize_device(md)
                if arm in ("off", "on"):
                    got[arm] = [_chips(t) for t in outs]
                walls[arm] = _wall(md, run)
            os.environ[FLAG] = "0"
            eq = [all(_bits_equal(a, b) for a, b in zip(got["off"][i], got["on"][i])) for i in range(len(outs))]
            per_chip = [
                all(_bits_equal(got["off"][i][d], got["on"][i][d]) for i in range(len(outs))) for d in range(32)
            ]
            ok &= all(eq)
            off = statistics.median(walls["off"][1] + walls["off2"][1])
            on = statistics.median(walls["on"][1] + walls["on2"][1])
            r = dict(T=T, bitexact=all(eq), chips_equal=sum(per_chip), off_us=round(off, 2), on_us=round(on, 2))
            r["saving_us"] = round(off - on, 2)
            r["walls"] = {a: [round(v, 2) for v in w[1]] for a, w in walls.items()}
            res[f"{name}_T{T}"] = r
            print(f"DENSE_PLACE {name} " + json.dumps(r), flush=True)
            for t in outs:
                ttnn.deallocate(t)
    if os.environ.get("DP_CHAIN", "0") == "1":
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC

        for k, v in (("DSV41_MHC_LANEPAR", "1"), ("DSV41_MHC_PAR_SINKHORN", "1"), ("DSV41_MHC_PRE16", "1")):
            os.environ.setdefault(k, v)
        upf = lambda t: ttnn.from_torch(
            t,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        mhc = DSV41MHC(md, torch.randn(24, 4 * DIM) * 0.02, torch.randn(24) * 0.3, torch.tensor([0.4, 0.3, 0.5]))
        mw = upf(torch.rand(1, 1, 1, DIM) + 0.5)
        for name, make in ops.items():
            for T in [t for t in TS if name != "sh" or t <= 8]:
                xs, pre = upf(torch.randn(T, 1, 4, DIM)), upf(torch.rand(T, 1, 1, 4))
                run, outs = make(T)
                chain = lambda: (mhc.mixes_collapse(xs, pre, mw, 1e-20), run())
                walls = {}
                for arm in ("off", "on", "off2", "on2"):
                    os.environ[FLAG] = "1" if arm.startswith("on") else "0"
                    chain()
                    ttnn.synchronize_device(md)
                    walls[arm] = _wall(md, chain)
                os.environ[FLAG] = "0"
                off = statistics.median(walls["off"][1] + walls["off2"][1])
                on = statistics.median(walls["on"][1] + walls["on2"][1])
                r = dict(op=name, T=T, off_us=round(off, 2), on_us=round(on, 2), saving_us=round(off - on, 2))
                res[f"chain_{name}_T{T}"] = r
                print("DENSE_CHAIN " + json.dumps(r), flush=True)
                for t in outs:
                    ttnn.deallocate(t)
    json.dump(res, open(os.path.join(OUT, "dense_place.json"), "w"), indent=1)
    print("DENSE_PLACE_DONE ok=" + str(ok), flush=True)
    assert ok
