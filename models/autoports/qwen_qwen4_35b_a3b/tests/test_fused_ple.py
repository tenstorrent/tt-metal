# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused PLE decode program (layer 1): tt/fused/ple.py PleLayer + PleHost.

Slots r < B decode positions p_r + t (t < NSTEP) of the golden sequence (short.pt): h = L1.in_hyper, emb from the
host tables at the golden n-gram ids, initial conv state = fp32 cin of the 9 previous positions (bf16-rounded).
Per step: device hout vs an fp32 golden on the same bf16 inputs and the device's own state, state shift exact,
new state row vs golden cin, chips identical; host ids vs the dump; timestamps. Env: B, NSTEP, NREP.
"""
import os
import sys
import time

import numpy as np
import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from qwen4_ref import Qwen4Ref  # noqa: E402
from tt.fused.common import active_tensor, ts_read, write_active  # noqa: E402
from tt.fused.gdn_layer import GdnShared  # noqa: E402
from tt.fused.ple import HUB, PleHost, PleLayer, emb_tensor, golden_step, write_emb  # noqa: E402
from tt.weights import WeightLoader  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/short.pt"
TICK = 1.35e3  # ticks per us
LI = 1


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def bf(x):
    return x.bfloat16().float()


def report_ts(st, plan):
    allc = [(x, y) for y in range(10) for x in range(11)]
    ci = {c: i for i, c in enumerate(allc)}
    wk = [ci[c] for c in plan.wk]
    hub = ci[HUB]
    for chip in range(st.shape[0]):
        s = st[chip]
        t0 = min(s[i, r, 0] for i in wk + [hub] for r in range(2))
        f = lambda i, r, k: (s[i, r, k] - t0) / TICK  # noqa: E731
        mx = lambda r, k: max(f(i, r, k) for i in wk)  # noqa: E731
        md_ = lambda r, k: float(np.median([f(i, r, k) for i in wk]))  # noqa: E731
        print(f"chip{chip} (us from first start):")
        print(
            f"  hub: emb read {f(hub, 0, 1):.1f}, emb mcast done {f(hub, 1, 1):.1f}, partials in {f(hub, 1, 2):.1f},"
            f" g mcast done {f(hub, 1, 3):.1f}; S exchange: own S {f(hub, 0, 4):.1f}, sent {f(hub, 0, 5):.1f},"
            f" other chip's S in {f(hub, 0, 6):.1f}"
        )
        print(
            f"  workers (med/max): inputs {md_(0, 1):.1f}/{mx(0, 1):.1f}  emb in {md_(1, 4):.1f}/{mx(1, 4):.1f}"
            f"  weights done {md_(0, 2):.1f}/{mx(0, 2):.1f}  state in {md_(0, 3):.1f}/{mx(0, 3):.1f}"
            f"  partial sent {md_(1, 5):.1f}/{mx(1, 5):.1f}  g in {md_(1, 6):.1f}/{mx(1, 6):.1f}"
            f"  done {md_(1, 7):.1f}/{mx(1, 7):.1f}"
        )
        per_bank = {b: max(f(i, 0, 2) for j, i in enumerate(wk) if j % 8 == b) for b in range(8)}
        print("  weights done per bank (max):", {b: round(v, 1) for b, v in per_bank.items()})
        tot = mx(1, 7)
        mb = (2048 * 4096 + 2048 * 2048) * 1088 / 1024 + 2 * 9 * 32 * 8192 * 2 + 2 * 32 * 8192 * 4 + 32 * 2048 * 2
        print(
            f"  TOTAL {tot:.1f} us; DRAM bytes {mb/1e6:.1f} MB -> floor {mb/512e3:.1f} us @512 GB/s"
            f" -> {tot/(mb/512e3):.2f}x"
        )


def main():
    B = int(os.environ.get("B", "32"))
    nstep = int(os.environ.get("NSTEP", "3"))
    nrep = int(os.environ.get("NREP", "20"))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    fails = []
    try:
        Lw = WeightLoader(md)
        ref = Qwen4Ref(cache_dense=False)
        gold = torch.load(GOLD, map_location="cpu", weights_only=False, mmap=True)
        d = gold["dump"]
        toks = gold["tokens"].long()
        hin_all = d[f"L{LI}.in_hyper"].float()
        ids_all = d[f"L{LI}.ple_ngram_ids"].long()
        out_ref = d[f"L{LI}.ple_out_hyper"].float()
        n = toks.numel()
        # ---- host ids vs the dump (one sequence in slot 0)
        hp = PleHost(ref, LI)
        hp.fresh(0)
        bad = 0
        for p in range(n):
            _, ids = hp.ids({0: int(toks[p])})
            bad += int((ids[0] != ids_all[p]).any())
        print(f"host n-gram ids vs dump: {n - bad}/{n} positions equal")
        if bad:
            fails.append(f"host ids differ at {bad} positions")
        emb_all = ref.ple_lookup(LI, ids_all).reshape(n, -1).float()
        # fp32 cin of every position (golden_step's last state row), sanity of golden_step vs the dump
        _, st_all = golden_step(Lw, LI, hin_all, emb_all, torch.zeros(9, n, 8192))
        cin_all = st_all[-1]
        hist = torch.cat([torch.zeros(9, 8192), cin_all])  # hist[9 + p] = cin[p]
        st_full = torch.stack([hist[i : i + n] for i in range(9)])  # [9, n, C]: rows p-9 .. p-1
        out_g, _ = golden_step(Lw, LI, hin_all, emb_all, st_full)
        print(f"golden_step vs dump ple_out_hyper: PCC {pcc(out_g[9:], out_ref[9:]):.7f}")
        # ---- timing of the host side for 32 users (ids + gather), warm and a fresh set of tokens
        for pre in (False, True) if os.environ.get("PLE_PRELOAD", "0") == "1" else (False,):
            hp2 = PleHost(ref, LI, preload=pre)
            assert torch.equal(hp2.gather(ids_all[:40]), emb_all[:40])
            for r in range(32):
                hp2.fresh(r)
            tt = []
            g = torch.Generator().manual_seed(int(time.time()))
            for k in range(5):  # random tokens: mostly table rows never touched before (cold for the mmap)
                tk = torch.randint(0, 248320, (32,), generator=g)
                t0 = time.perf_counter()
                hp2.emb_step({r: int(tk[r]) for r in range(32)})
                tt.append((time.perf_counter() - t0) * 1e3)
            extra = f", preload {hp2.t_preload:.1f} s" if pre else ""
            print(
                f"host emb_step (32 users, preload={pre}) ms: {[round(x, 2) for x in tt]}"
                f" (ids {hp2.t_ids*1e3/5:.3f} ms avg{extra})"
            )
            del hp2

        # ---- device
        sh = GdnShared(md)
        pos = [20 + 4 * r for r in range(32)] if B > 1 else [100] + [0] * 31

        def shard_rows(x):  # [32, C] fp32 -> sharded [64, C] (both chips the same)
            t = ttnn.from_torch(
                torch.cat([x, x]).float(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
            )
            return ttnn.to_device(t, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        st0 = torch.zeros(9, 1, 32, 8192)
        for r in range(B):
            st0[:, 0, r] = bf(st_full[:, pos[r]])
        st_dev = ttnn.to_device(
            ttnn.from_torch(
                st0.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
            ),
            md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        hin = shard_rows(torch.zeros(32, 8192))
        hout = shard_rows(torch.zeros(32, 8192))
        emb = emb_tensor(md)
        # MASK=1: active-slot mask (random per step, all ones on the last step); inactive rows must stay bit-identical
        use_mask = os.environ.get("MASK", "0") == "1"
        t_act = active_tensor(md) if use_mask else None
        rng = np.random.default_rng(7)
        layer = PleLayer(sh, Lw, B, hin, hout, emb, st_dev, LI, active=t_act)
        print(f"PleLayer: workers {layer.plan.wk[:8]}..., L1 per worker (CBs) {layer.l1_wk/1024:.0f} KB")

        def read_state():
            x = ttnn.to_torch(st_dev, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()
            return x.view(2, 9, 32, 8192)

        def read_rows(t):
            return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float().view(2, 32, 8192)

        for step in range(nstep):
            h = torch.zeros(32, 8192)
            e = torch.zeros(32, 2048)
            for r in range(B):
                h[r] = hin_all[pos[r] + step]
                e[r] = emb_all[pos[r] + step]
            prev = read_state()[0]  # [9, 32, C]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    torch.cat([h, h]).float(),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
                ),
                hin,
            )
            write_emb(emb, e, md)
            act = np.ones(32, dtype=bool)
            if use_mask and step < nstep - 1:
                act = rng.random(32) < 0.6
                act[rng.integers(B)] = True  # at least one active row to check against the golden
                write_active(t_act, act, md)
            elif use_mask:
                write_active(t_act, act, md)
            ar = [r for r in range(B) if act[r]]
            layer.run(step % 2)
            ttnn.synchronize_device(md)
            o = read_rows(hout)
            s = read_state()
            g, gst = golden_step(Lw, LI, h[:B], bf(e[:B]), prev[:, :B])
            g, gst = g[ar], gst[:, ar]
            p_ = pcc(o[0, ar], g)
            err = (o[0, ar] - g).abs()
            chips = bool((o[0, ar] == o[1, ar]).all() and (s[0] == s[1]).all())
            shift = bool((s[0, :8, ar] == prev[1:, ar]).all())
            ina = [r for r in range(32) if not act[r]]
            frozen = bool((s[0][:, ina] == prev[:, ina]).all()) if ina else True
            pcin = pcc(s[0, 8, ar], gst[8])
            cerr = (s[0, 8, ar] - gst[8]).abs().max().item()
            ref_p = pcc(o[0, ar], out_ref[[pos[r] + step for r in ar]])
            nan = bool(torch.isnan(o[0]).any() or torch.isnan(s[0]).any())
            print(
                f"step {step}: out PCC {p_:.6f} max abs {err.max():.4f} mean {err.mean():.5f} | vs dump {ref_p:.6f} |"
                f" cin PCC {pcin:.6f} max abs {cerr:.4f} | shift exact {shift} | chips equal {chips} | NaN {nan}"
                f" | active {len(ar)}/{B}, inactive rows ({len(ina)}) bit-identical {frozen}"
            )
            rel = (err.max() / g.abs().max()).item()
            print(f"   out max abs err / max |golden| = {rel:.2e}; |golden| max {g.abs().max():.2f}")
            if p_ < 0.99999 or pcin < 0.999 or not shift or not chips or nan or not frozen:
                fails.append(f"step {step}")
        # ---- perf (MASK=1: with a random mask, so the masked state writes are timed)
        if use_mask:
            pm = rng.random(32) < float(os.environ.get("MASKP", "0.6"))
            print(f"perf with active mask: {int(pm.sum())}/32 active")
            write_active(t_act, pm, md)
        ttnn.synchronize_device(md)
        t0 = time.time()
        for i in range(nrep):
            layer.run(i % 2)
        ttnn.synchronize_device(md)
        print(f"avg wall per launch (untraced): {(time.time()-t0)/nrep*1e6:.1f} us")
        report_ts(ts_read(sh.ts, md), layer.plan)
    finally:
        ttnn.close_mesh_device(md)
    print("FAILS:", fails if fails else "none")
    print("PASS" if not fails else "FAIL")


if __name__ == "__main__":
    main()
