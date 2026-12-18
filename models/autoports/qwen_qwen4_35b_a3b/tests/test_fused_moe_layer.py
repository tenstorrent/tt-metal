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
from tt.fused.common import open_q4_mesh, ts_read  # noqa: E402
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
    # hyper state is fp32 (hin/hout [64, 8192] fp32 TILE, sharded)

    md = open_q4_mesh()  # fabric 1D, enlarged kernel-config ring (CB base +72 KB)
    try:
        L = WeightLoader(md)
        xa, inj = hc_mix(L, li, h[:B])
        y_ref, ids_ref, lg_ref, _ = torch_moe(L, li, xa)
        hn_ref = (h[:B].view(B, 4, 2048) + y_ref[:, None, :] * inj[:, :, None]).reshape(B, 8192)
        sh = GdnShared(md)
        hin = dev(torch.cat([h, h]), md, ttnn.float32, shard=True)
        hout = dev(torch.zeros(64, 8192), md, ttnn.float32, shard=True)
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
        res_self = os.environ.get("RES_SELF", "0") == "1"
        if res_self:  # resident HC blob linked to itself: the checked run reads the blob the warm-up run left in L1
            from tt.fused.gdn_layer import link_resident

            print("resident blob self-links:", link_resident([lay, lay]))
            lay.run(par)
            ttnn.synchronize_device(md)
        t0 = time.time()
        lay.run(par)
        ttnn.synchronize_device(md)
        print(f"first run (incl. compile) {time.time()-t0:.1f} s")
        ts = ts_read(t["ts"], md)
        for c in range(2):
            hit = int((ts[c, :64, 0, 40] > ts[c, :64, 0, 0]).sum())
            fill = int((ts[c, :64, 0, 42] > ts[c, :64, 0, 0]).sum())
            print(f"chip{c}: resident blob hits {hit}/64, refills {fill}/64")
        bad = la.check(ts[0, :, 0, 192:256])
        print("CB placement:", "OK" if not bad else f"{len(bad)} mismatches, e.g. {bad[:5]}")

        ho = back(t["hout"], md).view(2, 32, 8192)
        if os.environ.get("DUMP"):  # bit-identity checks across kernel changes
            torch.save(ho, os.environ["DUMP"])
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
        # fp32 golden (fp32 h -> fp32 mix -> fp32 MoE -> combine). Spec: same routing, i.e. rows where the golden's
        # own 8th/9th logit gap is a near-tie (< TIE) take the device's ids; any routing difference on a non-tie golden
        # row fails the test.
        topg = lg_ref.sort(-1, descending=True).values
        tie_g = (topg[:, 7] - topg[:, 8]) < TIE
        same_g = torch.tensor([set(ids[0, b].tolist()) == set(ids_ref[b].tolist()) for b in range(B)])
        n_bad_g = int((~same_g & ~tie_g).sum())
        ids_g = torch.where(tie_g[:, None], ids[0], ids_ref)
        y_g, _, _, _ = torch_moe(L, li, xa, ids=ids_g)
        hn_g = (h[:B].view(B, 4, 2048) + y_g[:, None, :] * inj[:, :, None]).reshape(B, 8192)
        print(
            f"golden routing: {int(same_g.sum())}/{B} rows equal to the device's, near-tie golden rows "
            f"{int(tie_g.sum())} (forced to device ids), mismatches on non-tie rows {n_bad_g}"
        )
        ok &= n_bad_g == 0
        for c in range(2):
            px = pcc(dx[c, :B], xa)
            ph = pcc(ho[c, :B] - h[:B], hn_g - h[:B])
            print(
                f"chip{c}: mixed x pcc {px:.6f} | hyper delta pcc vs fp32 golden {ph:.6f} | maxabs delta err "
                f"{(ho[c, :B] - hn_g).abs().max():.2e} (delta max {(hn_g - h[:B]).abs().max():.3f})"
            )
            ok &= px > 0.9999 and ph > 0.999
        py_same = pcc(ysum, y_same)
        py_ref = pcc(ysum, y_ref)
        print(
            f"moe out (sum of chip partials): pcc vs torch on device x + device routing {py_same:.6f} | "
            f"vs fp32 golden (golden routing) {py_ref:.6f}, (same routing) {pcc(ysum, y_g):.6f} | routing: ids equal on both chips {bool((ids[0] == ids[1]).all())}, "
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
        if os.environ.get("BATCHDEP", "0") == "1":  # batch invariance: rows kept must give bit-identical outputs
            g = torch.Generator().manual_seed(1)
            h2 = h.clone()
            h2[16:B] = torch.randn(max(B - 16, 0), 8192, generator=g) * torch.linspace(0.2, 3.0, 8192)
            h3 = torch.zeros_like(h)
            h3[5] = h[5]
            for name, hv, rows in (("rows 16.. replaced", h2, list(range(min(16, B)))), ("row 5 alone", h3, [5])):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(
                        torch.cat([hv, hv]),
                        dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
                    ),
                    hin,
                )
                lay.run(par)
                ttnn.synchronize_device(md)
                hv_o = back(t["hout"], md).view(2, 32, 8192)
                nd = int((hv_o[:, rows] != ho[:, rows]).any(-1).sum())
                other = [r_ for r_ in range(B) if r_ not in rows]
                nch = int((hv_o[:, other] != ho[:, other]).any(-1).sum())
                print(f"BATCHDEP {name}: other rows changed {nch}/{2 * len(other)} (input sanity)")
                print(
                    f"BATCHDEP {name}: rows differing {nd}/{2 * len(rows)}, max|d| {(hv_o[:, rows] - ho[:, rows]).abs().max():.3g}"
                )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    torch.cat([h, h]),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
                ),
                hin,
            )

        if os.environ.get("ACT"):  # active-slot mask: ACT=1,2,8 -> first n slots active (MoeLayer active=)
            from tt.fused.common import active_tensor, write_active

            def put_h(hv):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(
                        torch.cat([hv, hv]),
                        dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
                    ),
                    hin,
                )

            def run_get():
                lay.run(par)
                lay.run(par)
                ttnn.synchronize_device(md)
                a = ts_read(t["ts"], md)[0].astype(np.float64)
                st = a[:, :, 0]
                t0c = st[st > 0].min()
                end = (a[:, :, 190].max() - t0c) * TICK_US
                tk = (a[RHUB, 1, 22] - t0c) * TICK_US
                return back(t["hout"], md).view(2, 32, 8192), end, tk

            act = active_tensor(md)
            lay.active = act
            lay.rebuild()
            ho_m, end_m, tk_m = run_get()
            print(
                f"ACT mask all ones: rows differing vs no mask {int((ho_m[:, :B] != ho[:, :B]).any(-1).sum())}/{2 * B}, "
                f"end {end_m:.1f} us, topk {tk_m:.1f} us"
            )
            # subset case: rows >= n copy row 0's input, so their routes are a subset of the active rows' routes
            for n in [int(v) for v in os.environ["ACT"].split(",")]:
                h4 = h.clone()
                h4[n:B] = h[0]
                put_h(h4)
                write_active(act, [1] * B, md)
                ho_all, end_all, tk_all = run_get()
                write_active(act, [1] * n, md)
                ho_n, end_n, tk_n = run_get()
                nd = int((ho_n[:, :n] != ho_all[:, :n]).any(-1).sum())
                print(
                    f"ACT n={n} subset routes: active rows differing vs all-active {nd}/{2 * n} "
                    f"max|d| {(ho_n[:, :n] - ho_all[:, :n]).abs().max():.3g}; end {end_all:.1f} -> {end_n:.1f} us"
                )
                # real routes: the other rows keep their own inputs (stale-slot case), masked out
                put_h(h)
                ho_r, end_r, tk_r = run_get()
                ids_n = ttnn.to_torch(t["ids"], mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).view(2, 32, 8)
                Un = len(torch.unique(ids_n[0, :n].long()))
                nd = int((ho_r[:, :n] != ho[:, :n]).any(-1).sum())
                print(
                    f"ACT n={n} own routes: union U={Un}, active rows differing vs all-active {nd}/{2 * n} "
                    f"max|d| {(ho_r[:, :n] - ho[:, :n]).abs().max():.3g}; chip0 end {end_r:.1f} us "
                    f"(all active {end_m:.1f}), topk {tk_r:.1f} us (all {tk_m:.1f})"
                )
            put_h(h)
            lay.active = None
            lay.rebuild()

        U = len(torch.unique(ids[0]))
        moe_bytes = 576 * 2048 + (1 + U) * 1536 * 1088
        # per HC core: wd+wu blob, fp32 x in, bf16 nw, fp32 hout out; const tiles
        hc_bytes = 64 * (68 * 1088 + 4 * 4096 + 4 * 2048 + 4 * 4096) + 12 * 2048 * 64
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
