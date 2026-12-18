# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused MoE decode layer half (HC mix -> MoE -> 2-chip all-reduce -> HC combine), one program
per chip, against torch fp32 with real layer weights.
Env: B (users), LI (layer, default 0), NREP (timed reruns), FORCED=1 (forced routing = fp32 ids), PAR (default 1)."""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
sys.path.insert(0, HERE)
from test_fused_moe import torch_moe  # noqa: E402
from tt.fused.common import ts_read  # noqa: E402
from tt.fused.gdn_layer import GdnShared, dev  # noqa: E402
from tt.fused.moe_layer import HC, LEAD, MHUB, RHUB, MoeLayer  # noqa: E402
from tt.weights import WeightLoader  # noqa: E402

EPS = 1e-6
TICK_US = 1 / 1350.0
TIE = 3e-3


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def back(t, md):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()


def hc_mix(L, li, h):
    pa = f"layers.{li}.mlp_hyper_connection."
    nw = L.raw(pa + "hc_norm.weight").float()
    wd = L.raw(pa + "input_mix_weight_down.weight").float()
    winj = L.raw(pa + "block_inject_weight.weight").float()
    wu = L.raw(pa + "input_mix_weight_up.weight").float()
    T = h.shape[0]
    xs = h.view(T, 4, 2048)
    xn = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + EPS)).reshape(T, 8192) * (1 + nw)
    g = torch.sigmoid(F.silu(xn @ wd.T / 4) @ wu.T).view(T, 4, 2048)
    xa = (g * xn.view(T, 4, 2048)).mean(1)
    inj = 2 * torch.sigmoid(xn @ winj.T / 4)
    return xa, inj


def main():
    B = int(os.environ.get("B", "1"))
    li = int(os.environ.get("LI", "0"))
    nrep = int(os.environ.get("NREP", "5"))
    par = int(os.environ.get("PAR", "1"))
    forced = os.environ.get("FORCED", "0") == "1"
    torch.manual_seed(0)
    h = torch.zeros(32, 8192)
    h[:B] = torch.randn(B, 8192) * torch.linspace(0.2, 3.0, 8192)
    h = h.bfloat16().float()

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        L = WeightLoader(md)
        xa, inj = hc_mix(L, li, h[:B])
        y_ref, ids_ref, lg_ref, _ = torch_moe(L, li, xa)
        hn_ref = (h[:B].view(B, 4, 2048) + y_ref[:, None, :] * inj[:, :, None]).reshape(B, 8192)
        sh = GdnShared(md)
        hin = dev(torch.cat([h, h]), md, shard=True)
        hout = dev(torch.zeros(64, 8192), md, shard=True)
        fids = None
        if forced:
            fids = ids_ref
        lay = MoeLayer(sh, L, li, B, hin, hout, forced_ids=fids)
        la, rl = lay.la, lay.roles
        tops = {
            "HC": max(la.top[i] for i in HC),
            "HC+exp": max([la.top[i] for i in rl["EXP"] if i < 64] or [0]),
            "exp": max(la.top[i] for i in rl["EXP"]),
            "router": max(la.top[i] for i in rl["RT"]),
            "leader": max(la.top[i] for i in LEAD),
            "mix hub": la.top[MHUB],
            "moe hub": la.top[RHUB],
        }
        print(f"CB ids {len(la.ids)}, L1 for CBs per role (KB):", {k: round(v / 1024, 1) for k, v in tops.items()})
        t = lay.t
        t0 = time.time()
        lay.run(par)
        ttnn.synchronize_device(md)
        print(f"first run (incl. compile) {time.time()-t0:.1f} s")
        ts = ts_read(t["ts"], md)
        bad = la.check(ts[0, :, 0, 192:256])
        print("CB placement:", "OK" if not bad else f"{len(bad)} mismatches, e.g. {bad[:5]}")

        ho = back(t["hout"], md).view(2, 32, 8192)
        dx = back(t["dbgx"], md).view(2, 32, 2048)
        dy = back(t["dbgo"], md).view(2, 32, 2048)
        ids = ttnn.to_torch(t["ids"], mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).view(2, 32, 8)[:, :B].long()
        ok = True
        # MoE on the device's own mixed x with the device's routing (isolates the MoE stage)
        xd = dx[0, :B]
        y_same, ids_d32, lg_d32, _ = torch_moe(L, li, xd, ids=ids[0])
        _, ids_fp, lgx, _ = torch_moe(L, li, xd)
        top = lgx.sort(-1, descending=True).values
        tie = (top[:, 7] - top[:, 8]) < TIE
        same_set = torch.tensor([set(ids[0, b].tolist()) == set(ids_fp[b].tolist()) for b in range(B)])
        n_bad = int((~same_set & ~tie).sum())
        ysum = dy[0, :B] + dy[1, :B]
        # same-routing reference: device mixed x and device routing (rows whose fp32 routing flips on a near-tie
        # would otherwise dominate the comparison)
        hn_same = (h[:B].view(B, 4, 2048) + y_same[:, None, :] * inj[:, :, None]).reshape(B, 8192)
        for c in range(2):
            px = pcc(dx[c, :B], xa)
            # hout is bf16: with |h| up to ~8 its rounding step (~0.03) is as large as the MoE delta, so the delta is
            # compared with the bf16-rounded reference; pb = what a perfect bf16 hout would score vs the fp32 delta
            hb = hn_same.bfloat16().float()
            ph = pcc(ho[c, :B] - h[:B], hn_ref - h[:B])  # vs full fp32 golden (info)
            pb = pcc(hb - h[:B], hn_same - h[:B])
            p32 = pcc(ho[c, :B] - h[:B], hn_same - h[:B])
            print(
                f"chip{c}: mixed x pcc {px:.6f} | hyper delta pcc vs same-routing fp32 ref {p32:.6f} (bf16 bound {pb:.6f}; vs full golden {ph:.6f}) maxabs "
                f"{(ho[c, :B] - hn_ref).abs().max():.4f}"
            )
            ok &= px > 0.9999 and p32 > pb - 0.002 and pcc(ho[c, :B], hn_same) > 0.99999
        py_same = pcc(ysum, y_same)
        py_ref = pcc(ysum, y_ref)
        print(
            f"moe out (sum of chip partials): pcc vs torch on device x + device routing {py_same:.6f} | "
            f"vs fp32 golden {py_ref:.6f} | routing: ids equal on both chips {bool((ids[0] == ids[1]).all())}, "
            f"match fp32 top-8 of device x {int(same_set.sum())}/{B} (near-tie rows {int(tie.sum())}, "
            f"mismatches on non-tie rows {n_bad}) | vs golden x ids {sum(set(ids[0,b].tolist()) == set(ids_ref[b].tolist()) for b in range(B))}/{B}"
        )
        if py_same < 0.999:  # diagnostics: per output tile, shared vs routed parts
            pf = f"layers.{li}.mlp."
            sg = L.raw(pf + "shared_expert.gate_proj.weight").float()
            su = L.raw(pf + "shared_expert.up_proj.weight").float()
            sd = L.raw(pf + "shared_expert.down_proj.weight").float()
            sgt = torch.sigmoid(xd @ L.raw(pf + "shared_expert_gate.weight").float().T)
            ysh = (F.silu(xd @ sg.T) * (xd @ su.T)) @ sd.T * sgt
            print(
                f"  diag: pcc(dev, shared only) {pcc(ysum, ysh):.4f} pcc(dev, routed only) {pcc(ysum, y_same - ysh):.4f}"
            )
            err = (ysum - y_same).view(B, 64, 32).abs().amax(dim=(0, 2))
            print("  diag: max err per output tile j:", [round(v, 3) for v in err.tolist()])
            # least squares: device partial of chip c ~ sum_e a_e * y_e(c) + a_s * shared(c), row 0
            gu = L.raw(pf + "experts.gate_up_proj")
            dn = L.raw(pf + "experts.down_proj")
            for c in range(2):
                sl = slice(256 * c, 256 * c + 256)
                cols = [((F.silu(xd[:1] @ sg[sl].T) * (xd[:1] @ su[sl].T)) @ sd[:, sl].T)[0]]
                for e in ids[0, 0].tolist():
                    g_ = xd[:1] @ gu[e, sl].float().T
                    u_ = xd[:1] @ gu[e, 512 + 256 * c : 768 + 256 * c].float().T
                    cols.append(((F.silu(g_) * u_) @ dn[e][:, sl].float().T)[0])
                A = torch.stack(cols, 1)
                sol = torch.linalg.lstsq(A.double(), dy[c, 0].double()[:, None]).solution[:, 0]
                res = (A.double() @ sol - dy[c, 0].double()).norm() / dy[c, 0].double().norm()
                w_ = F.softmax(lgx[0, ids[0, 0]], -1)
                print(
                    f"  diag chip{c} lstsq coeffs (shared, routed...) {[round(v, 4) for v in sol.tolist()]} rel resid {res:.3f}"
                )
                srt = sorted(ids[0, 0].tolist())
                print(f"     ids {ids[0, 0].tolist()} -> item {[1 + srt.index(e) for e in ids[0, 0].tolist()]}")
                print(
                    f"     expected: shared gate {sgt[0, 0]:.4f}, routed weights {[round(v, 4) for v in w_.tolist()]}"
                )
            for c in range(2):
                _, _, _, parts = torch_moe(L, li, xd, ids=ids[0])
                print(f"  diag chip{c}: partial pcc {pcc(dy[c, :B], parts[c]):.4f}")
        ok &= py_same > 0.999 and n_bad == 0 and bool((ids[0] == ids[1]).all())
        same = (ho[0, :B] - ho[1, :B]).abs().max().item()
        print(f"chips identical hyper out: maxabs diff {same}")
        ok &= same == 0
        print("PASS" if ok else "FAIL")

        U = len(torch.unique(ids[0]))
        moe_bytes = 576 * 2048 + (1 + U) * 1536 * 1088
        hc_bytes = 64 * (68 * 1088 + 8 * 2048) + 12 * 2048 * 64
        floor = (moe_bytes + hc_bytes) / 512e3
        print(
            f"B={B} U={U}: bytes/chip MoE {moe_bytes/1e6:.2f} MB + HC mix {hc_bytes/1e6:.2f} MB -> floor "
            f"{floor:.1f} us @512 GB/s"
        )
        if nrep:
            t0 = time.time()
            for i in range(nrep):
                lay.run(par if i % 2 == 0 else 1 - par)  # alternate parities as in the decoder
            ttnn.synchronize_device(md)
            print(f"avg wall {(time.time()-t0)/nrep*1e6:.1f} us (untraced, incl. dispatch)")
            if nrep % 2 == 0:  # last run had parity 1 - par: run once more for the stamps
                lay.run(par)
                ttnn.synchronize_device(md)
            ts = ts_read(t["ts"], md)
            EXP, RT = rl["EXP"], rl["RT"]
            for c in range(2):
                a = ts[c].astype(np.float64)
                st = a[:, :, 0]
                t0c = st[st > 0].min()

                def mx(cs, risc, slot):
                    v = [a[i, risc, slot] for i in cs if a[i, risc, slot] > 0]
                    return (max(v) - t0c) * TICK_US if v else float("nan")

                def mn(cs, risc, slot):
                    v = [a[i, risc, slot] for i in cs if a[i, risc, slot] > 0]
                    return (min(v) - t0c) * TICK_US if v else float("nan")

                d = dict(
                    hc_w_in=mx(HC, 0, 1),
                    go=mx([MHUB], 0, 14),
                    hc_h=mx(HC, 0, 13),
                    bin_sent=mx(HC, 1, 1),
                    xm_mcast=mx([MHUB], 1, 3),
                    xm_ready=mx(EXP + RT, 0, 20),
                    router_sent=mx(RT, 1, 20),
                    hub_lg=mx([RHUB], 0, 21),
                    topk=mx([RHUB], 1, 22),
                    ids_mcast=mx([RHUB], 1, 23),
                    W_mcast=mx([RHUB], 1, 24),
                    gu_done_min=mn(EXP, 1, 25),
                    gu_done_max=mx(EXP, 1, 25),
                    po_sent_max=mx(EXP, 1, 26),
                    pin_max=mx(HC, 0, 24),
                    yp_sent=mx(HC, 1, 27),
                    fabric_done=max(mx([MHUB], 0, 31), mx([MHUB], 1, 30)),
                    rr_in=mx(HC, 0, 26),
                    hn_written=mx(HC, 1, 28),
                    end=(a[:, :, 190].max() - t0c) * TICK_US,
                )
                print(f"chip{c} (us): " + " ".join(f"{k}={v:.2f}" for k, v in d.items()))
                if c == 0:
                    print(f"  measured {d['end']:.1f} us = {d['end']/floor:.2f}x of the 512 GB/s floor")
            np.save(os.path.join(MODEL, "logs", f"moe_layer_ts_B{B}.npy"), ts)
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
