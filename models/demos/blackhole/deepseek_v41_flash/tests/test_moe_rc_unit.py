# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One chip: the pieces of the in-column expert replicas (tt/moe_rc.py, DSV41_MOE_RC).

1. rc_choice (the per-round copy choice that renames ids of the dispatch metadata in place) against the host reference
   Plan.choice_ref, on the round A/B's real agent draws (MB_ROUTES npz), every layer and every mesh column's table.
2. copy_slots (the weight build): a 12 + R slot tensor built from a 12-slot one is bit-identical in its home slots and
   holds bit-identical copies in its replica slots.
3. moe_compute on the 12 + R tensor with the replicated experts' ids renamed to their replica ids gives the same output,
   bit for bit, as the stock 12-slot tensor with the original ids.

Env: MB_ROUTES (routes npz of moebal_emul.py), MB_RC_TABLE (npz of moebal_rc_table.py), MB_OUT.
"""
import json
import os
import time

import numpy as np
import pytest
import torch
from ttnn.operations.ccl import MoEActivationFunction

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

H, I, K_TOP, EPC = 5120, 2304, 6, 12
OUT = os.environ.get("MB_OUT", "/tmp/rcu")
ROUTES = os.environ.get("MB_ROUTES", "")
TABLE = os.environ.get("MB_RC_TABLE", "")
# c: choice vs reference, t: choice timing, w: slot copies and moe_compute on the copies
PARTS = os.environ.get("MB_RCU_PARTS", "ctw")


def _drain(md):
    d = ttnn.experimental.get_moe_tilize_drain_core(md, 4, 4, H)
    return ttnn.CoreRangeSet({ttnn.CoreRange(d, d)})


def _l1_rows(md, n, k):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_drain(md), [n, k], ttnn.ShardOrientation.ROW_MAJOR),
    )


def _u16(x):
    return ttnn.from_torch(
        torch.from_numpy(np.ascontiguousarray(x.astype(np.int32))), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16
    )


def _np(t):
    return ttnn.to_torch(t).numpy().astype(np.int64)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [pytest.param({"l1_small_size": 16384, "trace_region_size": 8_000_000}, id="t")], indirect=True
)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_moe_rc_unit(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    res = {}
    Z = dict(np.load(ROUTES))
    T = np.load(TABLE)

    # 1. rc_choice vs the host reference, R = 1 / 2 / 4, every layer x column, every draw of the npz
    for R in (1, 2, 4) if "c" in PARTS else ():
        p = moe_rc.Plan(T[f"rep_r{R}"], R)
        L = p.L
        tabs = np.stack([p.table(l, c) for l in range(L) for c in range(8)])  # page = l * 8 + c
        tab = ttnn.from_torch(
            torch.from_numpy(tabs.astype(np.int32)).reshape(1, L * 8, moe_rc.W_TAB),
            device=md,
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ok = tot = moved = 0
        bad = []
        for key in sorted(k for k in Z if k.startswith("off_k")):
            ids = Z[key].astype(np.int64)  # [L, T4, 6]
            T4 = ids.shape[1]
            o_idx = ttnn.to_device(_u16(ids[0].reshape(1, T4, K_TOP)), md, memory_config=_l1_rows(md, T4, K_TOP))
            for l in range(L):
                ref = p.choice_ref(l, ids[l])
                for c in range(8):
                    ttnn.copy_host_to_device_tensor(_u16(ids[l].reshape(1, T4, K_TOP)), o_idx)
                    moe_rc.rc_choice(o_idx, tab, l * 8 + c)
                    got = _np(o_idx).reshape(T4, K_TOP)
                    eq = np.array_equal(got, ref[c])
                    ok += int(eq)
                    tot += 1
                    moved += int((ref[c] >= 384).any())
                    if not eq and len(bad) < 5:
                        bad.append(dict(key=key, l=l, c=c, diff=int((got != ref[c]).sum())))
            ttnn.deallocate(o_idx)
        ttnn.deallocate(tab)
        res[f"choice_r{R}"] = dict(ok=ok, total=tot, with_moves=moved, bad=bad)
        print(
            f"RCU choice R={R}: {ok}/{tot} equal to the reference ({moved} with a moved expert) bad {bad}", flush=True
        )

    # T. rc_choice per call, traced: 40 calls (one per layer, each on its own o_idx with that layer's ids) against 1
    # call, tables on (R = 2) and off (no replica entries: the op only reads its table page)
    if "t" in PARTS:
        p = moe_rc.Plan(T["rep_r2"], 2)
        L = p.L
        tabs = {
            on: ttnn.from_torch(
                torch.from_numpy(np.stack([p.table(l, 0, on=on) for l in range(L)]).astype(np.int32)).reshape(
                    1, L, moe_rc.W_TAB
                ),
                device=md,
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for on in (True, False)
        }
        for zf, key in [
            (zf, key)
            for zf in os.environ.get("MB_TIME_ROUTES", ROUTES).split(",")
            for key in ("off_k3_s0", "off_k5_s0")
        ]:
            ids = np.load(zf)[key].astype(np.int64)
            T4 = ids.shape[1]
            host = [_u16(ids[l].reshape(1, T4, K_TOP)) for l in range(L)]
            o = [ttnn.to_device(h, md, memory_config=_l1_rows(md, T4, K_TOP)) for h in host]

            def upload():
                for l in range(L):
                    ttnn.copy_host_to_device_tensor(host[l], o[l])
                ttnn.synchronize_device(md)

            for on, npart in ((True, 1), (True, 2), (False, 1), (False, 2)):
                for l in range(L):
                    moe_rc.rc_choice(o[l], tabs[on], l, npart=npart)
                wall = {}
                for n in (1, L):
                    tid = ttnn.begin_trace_capture(md, cq_id=0)
                    for l in range(n):
                        moe_rc.rc_choice(o[l], tabs[on], l, npart=npart)
                    ttnn.end_trace_capture(md, tid, cq_id=0)
                    ws = []
                    for _ in range(7):
                        upload()
                        t0 = time.perf_counter()
                        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                        ttnn.synchronize_device(md)
                        ws.append(time.perf_counter() - t0)
                    ttnn.release_trace(md, tid)
                    wall[n] = float(np.median(ws)) * 1e6
                ok = True
                if on:
                    # the last replay ran every layer's call on freshly uploaded ids: compare with the reference
                    ok = all(np.array_equal(_np(o[l]).reshape(T4, K_TOP), p.choice_ref(l, ids[l])[0]) for l in range(L))
                per = (wall[L] - wall[1]) / (L - 1)
                res[f"time_{os.path.basename(zf)}_{key}_{'on' if on else 'off'}_p{npart}"] = dict(
                    T4=T4, wall_1_us=wall[1], wall_40_us=wall[L], us_per_call=per, ok=bool(ok)
                )
                print(
                    f"RCU time {os.path.basename(zf)} {key} T4={T4} tables {'on' if on else 'off'} npart {npart}: trace of 1 call {wall[1]:.1f} us, "
                    f"of {L} calls {wall[L]:.1f} us -> {per:.2f} us per call [M]; traced result = reference {ok}",
                    flush=True,
                )
            for t in o:
                ttnn.deallocate(t)
        for t in tabs.values():
            ttnn.deallocate(t)

    if "w" in PARTS:
        # 2. copy_slots, ring 40 prepared weights of random values (E = 12 -> 12 + R)
        os.environ.setdefault("MOE_COMPUTE_RING", "40")
        g = torch.Generator().manual_seed(1234)
        up = lambda shape: ttnn.from_torch(
            (torch.randn(*shape, generator=g) * 0.03).to(torch.bfloat16),
            device=md,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
        )
        w0, w1, w2 = up((1, EPC, H, I)), up((1, EPC, H, I)), up((1, EPC, I, H))
        w01p = ttnn.experimental.prepare_w0_w1_tensor_for_moe_compute(w0, w1, L=1, E=EPC, K=H, N=I)
        w2p = ttnn.experimental.prepare_w2_tensor_for_moe_compute(w2, L=1, E=EPC, N=I, K=H)
        for t in (w0, w1, w2):
            ttnn.deallocate(t)
        h01 = ttnn.experimental.quantize_weights_via_host(w01p, dtype=ttnn.bfloat4_b, memory_config=None)
        h2 = ttnn.experimental.quantize_weights_via_host(w2p, dtype=ttnn.bfloat4_b, memory_config=None)
        ttnn.deallocate(w01p)
        ttnn.deallocate(w2p)
        R = 2
        reps = {12: 3, 13: 7}  # replica slot -> source slot
        wmc = {
            e: ttnn.experimental.get_weight_mem_configs(
                md, num_layers=1, experts_per_device=e, hidden_size=H, intermediate_size=I, has_bias=False
            )
            for e in (EPC, EPC + R)
        }
        t01 = ttnn.to_device(h01, md, memory_config=wmc[EPC].w0_w1)
        t2 = ttnn.to_device(h2, md, memory_config=wmc[EPC].w2)
        pairs = {0: [(s, s) for s in range(EPC)] + [(s, d) for d, s in reps.items()]}
        r01, r2 = [], []
        for src, mc, acc in ((t01, wmc[EPC + R].w0_w1, r01), (t2, wmc[EPC + R].w2, r2)):
            sh = [int(v) for v in src.shape]
            dst = ttnn.allocate_tensor_on_device(
                ttnn.Shape(sh[:2] + [sh[2] + R] + sh[3:]), src.dtype, src.layout, md, mc
            )
            moe_rc.copy_slots(src, dst, pairs)
            a = ttnn.to_torch(ttnn.from_device(src))
            b = ttnn.to_torch(ttnn.from_device(dst))
            same = [bool(torch.equal(a[:, :, s], b[:, :, s])) for s in range(EPC)]
            rep_same = {d: bool(torch.equal(a[:, :, s], b[:, :, d])) for d, s in reps.items()}
            acc.append(dst)
            res.setdefault("copy", []).append(dict(shape=sh, home_equal=all(same), replica_equal=rep_same))
            print(f"RCU copy {sh}: home slots equal {all(same)}, replica slots equal {rep_same}", flush=True)
            del a, b

        # 3. moe_compute: stock 12 slots + original ids vs 12 + R slots + renamed ids
        chip_of = lambda e: 0 if e < EPC else 1 + (e - EPC) % 31
        mapping = lambda w: ttnn.from_torch(
            torch.tensor([[chip_of(e) for e in range(384)] + [0] * (w - 384)], dtype=torch.int32).repeat(32, 1),
            device=md,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.uint16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        map0, mapr = mapping(384), mapping(384 + R)
        outs = {}
        for N in (32, 96):
            gg = torch.Generator().manual_seed(N)
            x = ((torch.rand(1, N, H, generator=gg) - 0.5)).to(torch.bfloat16)
            # distinct ids per token; on even tokens one local expert (3 and 7 the hottest) at slot t % 6
            idx = torch.zeros(N, K_TOP, dtype=torch.int32)
            for t in range(N):
                row = torch.randperm(384 - EPC, generator=gg)[:K_TOP] + EPC
                if t % 2 == 0:
                    row[t % K_TOP] = [3, 7, 0, 3, 11, 7][(t // 2) % 6]
                idx[t] = row.to(torch.int32)
            sc = torch.rand(N, K_TOP, generator=gg).to(torch.bfloat16)
            idx_r = idx.clone()
            idx_r[idx == 3] = 384
            idx_r[idx == 7] = 385
            tt_x = ttnn.from_torch(x, device=md, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
            tt_s = ttnn.to_device(
                ttnn.from_torch(sc.reshape(1, N, K_TOP), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                md,
                memory_config=_l1_rows(md, N, K_TOP),
            )
            for arm, (ids, mp, a01, a2) in {"stock": (idx, map0, t01, t2), "rc": (idx_r, mapr, r01[0], r2[0])}.items():
                tt_i = ttnn.to_device(_u16(ids.numpy().reshape(1, N, K_TOP)), md, memory_config=_l1_rows(md, N, K_TOP))
                tt_out = ttnn.from_torch(
                    torch.zeros(K_TOP, N, H, dtype=torch.bfloat16),
                    device=md,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    dtype=ttnn.bfloat16,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                r = ttnn.experimental.moe_compute(
                    tt_x,
                    tt_i,
                    tt_s,
                    mp,
                    a01,
                    a2,
                    layer_id=0,
                    output_height_shard_dim=4,
                    intermediate_size=I,
                    cluster_axis=None,
                    optional_output_tensor=tt_out,
                    activation_type=MoEActivationFunction.CLAMPED_SILU,
                    activation_limit=10.0,
                    num_shared_experts_per_device=0,
                    math_fidelity=ttnn.MathFidelity.LoFi,
                    fp32_dest_acc_en=False,
                )
                ttnn.synchronize_device(md)
                o = ttnn.to_torch(r[5]).reshape(K_TOP, N, H)
                for j, t in enumerate(r):
                    if j != 5:
                        ttnn.deallocate(t)
                # only the (k, token) rows of local experts are written by this chip
                local = (ids < EPC) | (ids >= 384)
                outs[(N, arm)] = (o, local.T)
                ttnn.deallocate(tt_i)
            o0, m0 = outs[(N, "stock")]
            o1, m1 = outs[(N, "rc")]
            assert torch.equal(m0, m1)
            rows = m0.nonzero()
            a = o0[rows[:, 0], rows[:, 1]]
            b = o1[rows[:, 0], rows[:, 1]]
            eq = torch.equal(a.view(torch.int16), b.view(torch.int16))
            nz = bool(a.abs().sum() > 0)
            res[f"compute_N{N}"] = dict(rows=int(rows.shape[0]), bitexact=bool(eq), nonzero=nz)
            print(
                f"RCU compute N={N}: {rows.shape[0]} local (k, token) rows, rc vs stock bit-exact {eq}, nonzero {nz}",
                flush=True,
            )
    json.dump(res, open(os.path.join(OUT, "rcu.json"), "w"), indent=1)
    assert all(v["ok"] == v["total"] for k, v in res.items() if k.startswith("choice"))
    assert all(c["home_equal"] and all(c["replica_equal"].values()) for c in res.get("copy", []))
    assert all(v["ok"] for k, v in res.items() if k.startswith("time"))
    assert all(v["bitexact"] and v["nonzero"] for k, v in res.items() if k.startswith("compute"))
