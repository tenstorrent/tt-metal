# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dense2 (opt2), full 4x8 mesh: the min-byte attention front (DSV41_AF_MINBYTE, tt/af_minbyte.py) against the deployed attn_front.

Per T (D2M_T): q_lora / kv / q bits (rows < T, int16 view, all 32 chips), the stage-A y tiles (rows 0..8 MT - 1) against the deployed program's
y (stage 1), run-to-run repeatability (D2M_RERUN calls), then the traced wall per call of both, alternated D2M_ALT times. Settings as
deployed (ring 320, fp32 1, x split 1, DENSE_RECT 1, x in DRAM). D2M lines + FD_OUT/d2_minbyte.json.
"""

import os

for _k, _v in (("DSV41_DENSE_PLACE", "1"), ("DSV41_DENSE_RECT", "1")):
    os.environ.setdefault(_k, _v)

import json  # noqa: E402
import statistics  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_dense2_router import _chips, _wall  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import af_minbyte as MB  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.attn_front import attn_front, blaze_weight  # noqa: E402

DEV = dict(l1_small_size=16384, fabric_config=ttnn.FabricConfig.FABRIC_1D_RING, trace_region_size=100_000_000)
OUT = os.environ.get("FD_OUT", "/tmp/d2_minbyte")
ALT = int(os.environ.get("D2M_ALT", "3"))
DIM, QL, HD, NQ = 5120, 1280, 512, 64 * 512
KW = dict(eps=1e-6, ring_tiles=320, fp32=1, x_split=1, x_mcast=0, split=1)


def _bf(*s, sc=0.03):
    return (torch.randn(*s) * sc).bfloat16().float()


def _cmp(a, b, T):
    """a, b: per-chip lists -> diff counts on rows < T"""
    n = chips = 0
    mx = 0.0
    for x, y in zip(a, b):
        x, y = x[..., :T, :], y[..., :T, :]
        d = (x.contiguous().view(torch.int16) != y.contiguous().view(torch.int16)).sum().item()
        n += d
        chips += int(d > 0)
        if d:
            mx = max(mx, (x.float() - y.float()).abs().max().item())
    return dict(identical=n == 0, diff_elems=n, diff_chips=chips, max_abs=mx)


def _tiny_rows(row):
    """one staging row (256 bf16 = a tiny 8x32 tile, faces 8x16) -> [8, 32]"""
    return torch.cat([row[:128].reshape(8, 16), row[128:256].reshape(8, 16)], dim=1)


def _setup(md):
    torch.manual_seed(9)
    w1h, w2h = _bf(1, 1, DIM, QL + HD), _bf(1, 1, QL, NQ, sc=0.05)
    w1 = blaze_weight(md, w1h, ttnn.bfloat8_b, None, groups=[2, 2, 2, 1])
    w2 = blaze_weight(md, w2h, ttnn.bfloat8_b, 3, mesh_cols=8, groups=[2] * 8)
    w1mb = MB.mb_weight(md, w1h)
    dev = lambda t, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    gam = dev((1.0 + 0.2 * torch.randn(1, 1, 1, QL + HD)).expand(1, 1, 32, -1).contiguous())
    return w1, w2, w1mb, gam, dev


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_minbyte(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    cols = tuple(md.shape)[1]
    w1, w2, w1mb, gam, dev = _setup(md)
    res = {}
    for T in [int(v) for v in os.environ.get("D2M_T", "4,6,8,12,16").split(",")]:
        MT = 1 if T <= 8 else 2
        x = dev(torch.randn(1, 1, T, DIM).bfloat16().float())
        mk = lambda n: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
        )
        po, mo = (mk(QL), mk(HD), mk(NQ // 8)), (mk(QL), mk(HD), mk(NQ // 8))
        r = dict(T=T)
        try:
            attn_front(x, w1, w2, gam, *po, stage=3, **KW)
            MB.af_minbyte(x, w1mb, w2, gam, *mo, slot=0, **KW)
            ttnn.synchronize_device(md)
            gp = [_chips(t) for t in po]
            gm = [_chips(t) for t in mo]
            for k, a, b in zip(("q_lora", "kv", "q"), gp, gm):
                r[k] = _cmp(a, b, T)
            # stage A against the deployed program's y (stage 1: rows 0..8 MT - 1 of all 56 tiles, std tiles)
            yq = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 32, QL + HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
            )
            attn_front(x, w1, w2, gam, yq, *po[1:], stage=1, T=T, **KW)
            MB.af_minbyte(x, w1mb, w2, gam, *mo, slot=1, **KW)  # staging now holds this call's stage A
            ttnn.synchronize_device(md)
            yp = _chips(yq)
            st = _chips(MB._pool(md, MT)["st"])
            bad = badc = 0
            for i, (a, s) in enumerate(zip(yp, st)):
                c = i % cols
                a = a.reshape(32, QL + HD)
                s = s.reshape(-1, 256)
                d = 0
                for t in range(7):
                    g = 7 * c + t
                    for m in range(MT):
                        d += (
                            (
                                _tiny_rows(s[t * MT + m]).view(torch.int16)
                                != a[8 * m : 8 * m + 8, g * 32 : (g + 1) * 32].contiguous().view(torch.int16)
                            )
                            .sum()
                            .item()
                        )
                bad += d
                badc += int(d > 0)
            r["stageA_y"] = dict(identical=bad == 0, diff_elems=bad, diff_chips=badc)
            ttnn.deallocate(yq)
            # run to run
            rr = []
            for k in range(int(os.environ.get("D2M_RERUN", "4"))):
                MB.af_minbyte(x, w1mb, w2, gam, *mo, slot=k, **KW)
                ttnn.synchronize_device(md)
                g2 = [_chips(t) for t in mo]
                rr.append(all(_cmp(a, b, T)["identical"] for a, b in zip(gm, g2)))
            r["rerun_identical"] = rr
            print("D2M " + json.dumps(r), flush=True)
            # timing (16 calls per trace: the landing instances alternate)
            walls = {"prod": [], "minbyte": []}
            for _ in range(ALT):
                walls["prod"].append(_wall(md, lambda: attn_front(x, w1, w2, gam, *po, stage=3, **KW)))
                walls["minbyte"].append(_wall(md, lambda: MB.af_minbyte(x, w1mb, w2, gam, *mo, **KW)))
            med = {k: round(statistics.median(v), 2) for k, v in walls.items()}
            r.update(
                prod_us=med["prod"],
                minbyte_us=med["minbyte"],
                saving_us=round(med["prod"] - med["minbyte"], 2),
                walls={k: [round(v, 2) for v in vs] for k, vs in walls.items()},
            )
        except Exception as e:  # keep going with the next T
            import traceback

            traceback.print_exc()
            r["error"] = repr(e)[:400]
        res[f"T{T}"] = r
        print("D2M " + json.dumps(r), flush=True)
        for t in po + mo + (x,):
            ttnn.deallocate(t)
    with open(os.path.join(OUT, "d2_minbyte.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("D2M_DONE", flush=True)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_minbyte_prof(mesh_device):
    """eager deployed front and min-byte front under the device profiler (zones: stage A / push / stage B), T in D2M_PT, D2M_REPS each"""
    md = mesh_device
    w1, w2, w1mb, gam, dev = _setup(md)
    for T in [int(v) for v in os.environ.get("D2M_PT", "8,16").split(",")]:
        x = dev(torch.randn(1, 1, T, DIM).bfloat16().float())
        mk = lambda n: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
        )
        o = (mk(QL), mk(HD), mk(NQ // 8))
        for arm in ("prod", "minbyte"):
            call = (
                (lambda k: attn_front(x, w1, w2, gam, *o, stage=3, **KW))
                if arm == "prod"
                else (lambda k: MB.af_minbyte(x, w1mb, w2, gam, *o, slot=k, **KW))
            )
            call(0)
            call(1)
            ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            for k in range(int(os.environ.get("D2M_REPS", "2"))):
                call(k)
                ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            print(f"D2M_PROF_DONE T={T} arm={arm}", flush=True)
        for t in o + (x,):
            ttnn.deallocate(t)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_mbfused(mesh_device):
    """DSV41_AF_MINBYTE_FUSED (MB.af_minbyte_fused: stage A + push + stage B in one program per chip) against the deployed front and the
    3-program min-byte form, per T in D2F_T: q_lora / kv / q bits on every chip, D2F_RERUN reruns, traced walls of all three alternated
    D2M_ALT times (D2F_XMCAST=1: stage-A x multicast in both min-byte forms). D2F_PROF=1: eager calls under the device profiler only.
    D2F lines + FD_OUT/d2_mbfused.json."""
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    if os.environ.get("D2F_XMCAST", "0") == "1":
        os.environ["DSV41_AF_MINBYTE_XMCAST"] = "1"
    prof = os.environ.get("D2F_PROF", "0") == "1"
    w1, w2, w1mb, gam, dev = _setup(md)
    res = {}
    for T in [int(v) for v in os.environ.get("D2F_T", "4,6,8,12,16").split(",")]:
        x = dev(torch.randn(1, 1, T, DIM).bfloat16().float())
        mk = lambda n: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
        )
        po, mo, fo = [(mk(QL), mk(HD), mk(NQ // 8)) for _ in range(3)]
        prod = lambda: attn_front(x, w1, w2, gam, *po, stage=3, **KW)
        mbyte = lambda k=None: MB.af_minbyte(x, w1mb, w2, gam, *mo, slot=k, **KW)
        fused = lambda k=None: MB.af_minbyte_fused(x, w1mb, w2, gam, *fo, slot=k, **KW)
        r = dict(T=T, xmcast=os.environ.get("DSV41_AF_MINBYTE_XMCAST", "0"))
        try:
            if prof:
                prod()
                fused(0)
                fused(1)
                ttnn.synchronize_device(md)
                ttnn.ReadDeviceProfiler(md)
                for k in range(int(os.environ.get("D2M_REPS", "2"))):
                    prod()
                    ttnn.synchronize_device(md)
                    mbyte(k)
                    ttnn.synchronize_device(md)
                    fused(k)
                    ttnn.synchronize_device(md)
                ttnn.ReadDeviceProfiler(md)
                print(f"D2F_PROF_DONE T={T}", flush=True)
            else:
                prod()
                fused(0)
                ttnn.synchronize_device(md)
                gp = [_chips(t) for t in po]
                gf = [_chips(t) for t in fo]
                for k_, a_, b_ in zip(("q_lora", "kv", "q"), gp, gf):
                    r[k_] = _cmp(a_, b_, T)
                rr = []
                for k in range(int(os.environ.get("D2F_RERUN", "4"))):
                    fused(k)
                    ttnn.synchronize_device(md)
                    g2 = [_chips(t) for t in fo]
                    rr.append(all(_cmp(a_, b_, T)["identical"] for a_, b_ in zip(gf, g2)))
                r["rerun_identical"] = rr
                print("D2F " + json.dumps(r), flush=True)
                # both landing instances of the 3-program form into the program cache (each instance is its own program; the
                # traces below alternate them)
                mbyte(0)
                mbyte(1)
                ttnn.synchronize_device(md)
                walls = {"prod": [], "minbyte": [], "fused": []}
                for _ in range(ALT):
                    walls["prod"].append(_wall(md, prod))
                    walls["minbyte"].append(_wall(md, mbyte))
                    walls["fused"].append(_wall(md, fused))
                med = {k_: round(statistics.median(v), 2) for k_, v in walls.items()}
                r.update(
                    us=med,
                    saving_fused_us=round(med["prod"] - med["fused"], 2),
                    saving_minbyte_us=round(med["prod"] - med["minbyte"], 2),
                    walls={k_: [round(v, 2) for v in vs] for k_, vs in walls.items()},
                )
        except Exception as e:  # keep going with the next T
            import traceback

            traceback.print_exc()
            r["error"] = repr(e)[:400]
        res[f"T{T}"] = r
        print("D2F " + json.dumps(r), flush=True)
        for t in po + mo + fo + (x,):
            ttnn.deallocate(t)
    with open(os.path.join(OUT, "d2_mbfused.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("D2F_DONE", flush=True)
    assert all(
        "error" not in v and all(v.get(k, {}).get("identical", True) for k in ("q_lora", "kv", "q"))
        for v in res.values()
    )
