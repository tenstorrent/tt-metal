"""MoE FFN sublayer program (tt/fused/moe_ffn.py) on real block weights vs fp64 references.

X is built so that the shortcut pre-read gives the reference's captured u (cache/moe_capture, the fp32 model's
shortcut_normed_in of the block); the mixer's partials (head write) are random. Checks: routes (device vs host on
the device model's logits, and vs the fp32 model's top-k), the shared hidden and rn slices in the act2 landing, and
the FFN partial z (sum of the TP slots in the hub's z landing) vs the device model (bfp8 weights, activations rounded
as their producers round them, device routing) and fp32. At TP < 4 the routed experts cover only the hidden slices of
the present chips (tt/moe), and the references do the same.
    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_moe_ffn --batch 1
"""
from __future__ import annotations

import argparse
import hashlib
import time

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.ccl import ccl_cores
import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import gap_report
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import (
    D, NCHIP, HubPlan, ResidualState, from_rtiles, to_rtiles)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.moe_ffn import MoEFFN, MoEWeights, moe_bank_cores, moe_fixed_cores, moe_layout
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.resident import Landings
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import GAIN_TOL, gain, round_srcb
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_dense_ffn import (
    MAX_FORGET, csr, rmsnorm, time_pair)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import (
    bfp8_roundtrip, pcc, span_cycles, summarize_trace)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import layout as L
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import role as MR

CAP = "/home/ttuser/bringup-nemochonk-claude/cache/moe_capture/u_capture.pt"


def tiles_to_rows(flat, B, K, R, RT):
    """[RT][K/32 tiles of R x 32] (face order) -> [B, K] float"""
    v = flat.float()[: RT * R * K]
    rows = []
    for rt in range(RT):
        rows.append(v[rt * R * K:(rt + 1) * R * K].reshape(K // 32, 2, R, 16).permute(2, 0, 1, 3).reshape(R, K))
    return torch.cat(rows)[:B]


def landing_shard(mesh, t, core, chip=0):
    g = mesh.compute_with_storage_grid_size()
    k = core.y * g.x + core.x
    a = ttnn.to_torch(ttnn.get_device_tensors(t)[chip])
    rows = a.shape[0] // (g.x * g.y)
    return a[k * rows:(k + 1) * rows].reshape(-1)


def read_z(state, parity, chip=0):
    """FFN partial: sum of the NCHIP slots of the hub's z[parity] landing -> [B, D]"""
    p = state.plan
    t = ttnn.to_torch(ttnn.get_device_tensors(state.z[parity])[chip]).float()
    t = t.reshape(p.H, NCHIP, p.RT, p.F, 1024)
    tot = t.sum(1)  # [H, RT, F, 1024]
    flat = tot.permute(1, 0, 2, 3).reshape(p.RT, p.H * p.F, 1024)
    return from_rtiles(flat.reshape(-1), p.R, p.RT, D, p.B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--per-bank", type=int, default=3, help="streamers per bank (after the 2 expert cores; 5 fit right of bank column 2)")
    ap.add_argument("--nc", type=int, default=24)
    ap.add_argument("--inactive", type=int, default=5, help="token made inactive (pos -1) when B > it; -1 none")
    a = ap.parse_args()
    B = a.batch
    blk = ckpt.blocks()[a.block]
    assert blk.ffn == "moe", blk
    t0 = time.time()
    w = MoEWeights(blk)
    pre = ckpt.sub(blk, "ffn")
    bias = ckpt.vec(pre + "router_biases").float()
    gamma_r = ckpt.vec(pre + "routed_expert_norm.weight").float()
    cap = torch.load(CAP)["data"]
    u_cap = cap[f"b{a.block:02d}.shortcut_normed_in"][:B].float()
    ids_cap = cap[f"b{a.block:02d}.topk_ids"][:B].long()
    torch.manual_seed(0)
    # X whose shortcut read normalises to u_cap: every stream = (u_cap / gamma_sc) / sum_s sigmoid(read_sc)
    a_t = u_cap / w.gamma_sc
    X = (a_t / torch.sigmoid(w.read_sc).sum()).unsqueeze(1).expand(B, 3, D).contiguous()
    X = X + 0.02 * a_t.abs().mean() * torch.randn(B, 3, D)  # streams differ a little
    Zm = 0.3 * torch.randn(NCHIP, B, D) * a_t.abs().mean()  # the mixer's partials (head write)
    prev_w, prev_r = torch.randn(3), torch.randn(3) + 2
    mesh = fmesh.open_mesh()
    try:
        TP = int(mesh.shape[1])
        grid = mesh.compute_with_storage_grid_size()
        # hub: 3 / 12 cores in the free middle columns
        from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import dram_bank_cores

        taken = moe_fixed_cores(mesh, a.per_bank, B=B)  # B=16 EPB=4: the streamers go around the hub
        H = 3 if B <= 8 else 12
        from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.moe_ffn import rect_of

        free = {(x, y) for y in range(grid.y) for x in range(grid.x)} - taken
        hub_cores = [ttnn.CoreCoord(x, y) for x, y in rect_of(free, H, grid)]
        lay = moe_layout(mesh, B, hub_cores, a.per_bank, a.nc)
        print("RES layout hub", [(c.x, c.y) for c in hub_cores], "routers", [(c.x, c.y) for c in lay["routers"]],
              "red", (lay["red"].x, lay["red"].y), "ccl", [(c.x, c.y) for c in ccl_cores(lay["ccl"])], "relay",
              (lay["relay"].x, lay["relay"].y), "combine", len(lay["combine"]), flush=True)
        plan = HubPlan(mesh, B, hub_cores)
        state = ResidualState(plan)
        p = plan
        land = Landings(mesh, B)
        res = MR.MoEResident(mesh, B, lay["red"])
        mw = MR.MoEDecodeWeights(mesh, blk)
        active = torch.ones(B, dtype=torch.bool)
        pos_addr, pos_t = 0, None
        if 0 <= a.inactive < B:
            active[a.inactive] = False
            pos = torch.arange(B, dtype=torch.int32).reshape(1, B)
            pos[0, a.inactive] = -1
            pos_t = ttnn.from_torch(pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            pos_addr = pos_t.buffer_address()
        kw = dict(prev_write_logits=prev_w.tolist(), prev_retention_logits=prev_r.tolist(), pos_addr=pos_addr)
        m1 = MoEFFN(mesh, state, land, res, mw, w, lay, parity=1, **kw)
        m0 = MoEFFN(mesh, state, land, res, mw, w, lay, parity=0, weight_tensor=m1.weights, **kw)
        wb = m1.floor_bytes
        print(f"RES host prep {time.time() - t0:.1f}s; B={B} TP={TP} streamed MB/chip {wb / 1e6:.2f} "
              f"(K2={m1.K2}: KS {m1.KS} pad {m1.P} S {m1.S})", flush=True)

        # ---- run once: head write consumes z[0] (host-written mixer partials), FFN partial lands in z[1]
        state.write_x(X)
        zl = [to_rtiles(Zm[c], p.R, p.RT).reshape(p.RT, p.flat, 1024) for c in range(NCHIP)]
        shards = [zl[c][:, h * p.F:(h + 1) * p.F].reshape(-1, 1024) for h in range(p.H) for c in range(NCHIP)]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.cat(shards), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), state.z[0])
        Xin = state.read_x(0).double()
        m1.run()
        ttnn.synchronize_device(mesh)

        # ---- references
        def norm(v, g):
            return rmsnorm(v, g.double())

        wr = 2.0 * torch.sigmoid(prev_w).double()
        ret = 1.0 - MAX_FORGET * torch.sigmoid(-prev_r).double()
        Xw = Xin * ret.view(1, 3, 1) + Zm.double().sum(0).unsqueeze(1) * wr.view(1, 3, 1)
        Xd = state.read_x(0).double()
        print(f"RES head write pcc {pcc(Xd - Xin, Xw - Xin):.7f} max|err| {float((Xd - Xw).abs().max()):.3g}",
              flush=True)
        u = norm(torch.einsum("s,bsd->bd", torch.sigmoid(w.read_sc).double(), Xin), w.gamma_sc)
        g = norm(torch.einsum("s,bsd->bd", torch.sigmoid(w.read).double(), Xw), w.gamma)
        uq, gq = round_srcb(u.float()).double(), round_srcb(g.float()).double()
        print(f"RES u vs captured u: pcc {pcc(u, u_cap.double()):.6f} gain {gain(u, u_cap.double()):.5f}", flush=True)
        q = lambda t: bfp8_roundtrip(t.contiguous()).double()  # noqa: E731  (streamer weights, [N, K] rows)
        gate_q, down_q, up_q = q(w.gate), q(w.down), q(w.up)
        w1q, w2q = q(w.w1s), q(w.w2s)
        Hh = L.HID_CHIP * TP
        ex_cache = {}

        def expert(e):
            if e not in ex_cache:
                ex_cache[e] = (ckpt.mxfp4(f"{pre}experts.{e}.w1")[:Hh].double(),
                               ckpt.mxfp4(f"{pre}experts.{e}.w2")[:, :Hh].double())
            return ex_cache[e]

        # routes: device record vs host routing of the device model's logits and the fp32 model's top-k
        logit_q = uq @ gate_q.T
        pq = torch.sigmoid(logit_q)
        ids_q = torch.topk(pq + bias.double(), 10, dim=-1).indices
        if res.resident:
            rec = res.read("routes", m1.moe.expert_cores[0])[0].view(torch.int32)[: B * 32].reshape(B, 32)
            ids_d, wts_d = rec[:, :10].long(), rec[:, 16:26].contiguous().view(torch.float32).double()
        else:  # program landings (routes not readable after the run): host routing of the device model's logits
            ids_d = ids_q
            wq = pq.gather(1, ids_q)
            wts_d = wq / wq.sum(-1, keepdim=True) * 3.16
        nact = int(active.sum())
        same_q = sum(set(ids_d[t].tolist()) == set(ids_q[t].tolist()) for t in range(B) if active[t])
        same_c = sum(len(set(ids_d[t].tolist()) & set(ids_cap[t].tolist())) for t in range(B) if active[t])
        print(f"RES routes: id sets equal to the device model's {same_q}/{nact}; overlap with the fp32 model's "
              f"top-10 {same_c}/{10 * nact}", flush=True)

        def routed(ids, wts, xv):
            acc = torch.zeros(B, L.LATENT, dtype=torch.float64)
            for t in range(B):
                if not active[t]:
                    continue
                for s in range(10):
                    w1, w2 = expert(int(ids[t, s]))
                    acc[t] += (csr(xv[t] @ w1.T) * float(wts[t, s])) @ w2.T
            return acc

        xq = round_srcb((uq @ down_q.T).float()).double()
        acc_q = routed(ids_d, wts_d, xq)
        rn_q = norm(acc_q, gamma_r)
        rn_q[~active] = 0
        rn_qr = round_srcb(rn_q.float()).double()
        hq = round_srcb(csr(gq @ w1q.T).float()).double()
        z_q = hq @ w2q.T + rn_qr @ up_q.T
        # fp32 model: fp32 weights and activations, its own routing
        lf = u @ w.gate.double().T
        pf = torch.sigmoid(lf)
        ids_f = torch.topk(pf + bias.double(), 10, dim=-1).indices
        wf = pf.gather(1, ids_f)
        wf = wf / wf.sum(-1, keepdim=True) * 3.16
        same_f = sum(len(set(ids_d[t].tolist()) & set(ids_f[t].tolist())) for t in range(B) if active[t])
        print(f"RES routes vs fp32 gate on the same u (bfp8 gate + rounded u effect): overlap {same_f}/{10 * nact}",
              flush=True)
        acc_f = routed(ids_f, wf, u @ w.down.double().T)
        rn_f = norm(acc_f, gamma_r)
        rn_f[~active] = 0
        z_f = csr(g @ w.w1s.double().T) @ w.w2s.double().T + rn_f @ w.up.double().T

        # act2 landing on the relay core: shared hidden | pad | rn slice (this chip's)
        if f"moe_act2_{TP}" in land.t:  # resident landings only (NCF_LANDINGS=resident); program landings are not read
            L2 = land.t[f"moe_act2_{TP}"][0]
            a2 = tiles_to_rows(landing_shard(mesh, L2, lay["relay"], 0), B, m1.K2 * 32, p.R, p.RT).double()
            KS, P_, S = m1.KS, m1.P, m1.S
            print(f"RES act2 chip0 shared hidden vs model: pcc {pcc(a2[:, :KS * 32], hq[:, :KS * 32]):.6f} gain "
                  f"{gain(a2[:, :KS * 32], hq[:, :KS * 32]):.5f}; pad max {float(a2[:, KS * 32:(KS + P_) * 32].abs().max()):.3g}; "
                  f"rn vs model: pcc {pcc(a2[active][:, (KS + P_) * 32:], rn_qr[active][:, :S * 32]):.6f} gain "
                  f"{gain(a2[active][:, (KS + P_) * 32:], rn_qr[active][:, :S * 32]):.5f}", flush=True)
        ok_all = True
        for chip in range(TP):
            zr = read_z(state, 1, chip)
            zd = zr.double()
            # bit-exact fingerprint of z (opt-in kernel variants that must not change the math compare these lines)
            print(f"RES chip{chip} z bits sha1 {hashlib.sha1(zr.float().contiguous().view(torch.int32).numpy().tobytes()).hexdigest()[:16]}", flush=True)
            gqv, gfv = gain(zd, z_q), gain(zd, z_f)
            ok = pcc(zd, z_q) > 0.999 and abs(gqv - 1) <= GAIN_TOL
            ok_all &= ok
            print(f"RES chip{chip} z pcc(dev model)={pcc(zd, z_q):.6f} pcc(fp32)={pcc(zd, z_f):.6f} rel err(dev model) "
                  f"{float((zd - z_q).norm() / z_q.norm()):.3e} gain(dev model) {gqv:.5f} gain(fp32) {gfv:.5f} "
                  f"{'PASS' if ok else 'FAIL'}", flush=True)
        print(f"RES moe_ffn {'PASS' if ok_all else 'FAIL'}", flush=True)
        summarize_trace(m1.prog, None)
        m0.run()  # compile before the trace capture
        ttnn.synchronize_device(mesh)
        us = time_pair(mesh, [m0.prog, m1.prog])
        sp = span_cycles(m1.prog)
        nu = len({int(e) for t in range(B) if active[t] for e in ids_d[t]})
        ex_bytes = nu * L.expert_stride("bfp8") * L.BANKS
        fl = (wb + ex_bytes) / 512e3
        print(f"RES span us {[round(v / 1350, 1) for v in sp]}", flush=True)
        print(f"RES gap (span0, gap, span1) us per chip {gap_report(m0.prog, m1.prog)}; footprint {m1.prog.footprint()}", flush=True)
        # The timed replays run on an evolving residual state (each run's partial feeds the next run's u), so their
        # routes are not the checked run's: us/program is a mean over other routes than `nu`. The last replay's
        # experts (expert BRISC value record: touches << 12 | experts) and device span give a like-for-like ratio.
        tr_last = m1.prog.read_trace()
        ecores = {(c.x, c.y) for _, c in lay["experts"]}
        nl = []
        for ci, tr in tr_last.items():
            for (x, y), rr in tr.items():
                if (x, y) not in ecores:
                    continue
                nl += [e & 0xFFF for e, t in rr.get("brisc", []) if e >= 0x10000000]
        print(f"RES TIME B={B} us/program={us:.2f} (mean over the timed replays; their routes differ from the checked "
              f"run's) checked-run floor_us={fl:.1f} (streamed {wb / 1e6:.2f} MB + {nu} experts {ex_bytes / 1e6:.2f} MB)",
              flush=True)
        if nl:
            nlast = max(nl)
            fl_last = (wb + nlast * L.expert_stride("bfp8") * L.BANKS) / 512e3
            sp0 = sp[0] / 1350
            print(f"RES last replay: {nlast} experts, span chip0 {sp0:.1f} us, floor {fl_last:.1f} us, "
                  f"span/floor {sp0 / fl_last:.3f}", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)
