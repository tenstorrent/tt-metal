# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused GDN decode layer, attention half (HC mix -> qkvzab proj -> GDN -> out-proj ->
2-chip all-reduce -> HC combine), one program per chip, against torch fp32 with real layer weights.
Env: B (users), LI (layer, default 0), NREP (timed reruns)."""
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
from qwen4_ref import gdn_recurrent, l2norm  # noqa: E402
from tt.fused.common import active_tensor, open_q4_mesh, ts_read, write_active  # noqa: E402
from tt.fused.gdn_layer import GDN, HC, HUB, LEAD, PROJ, GdnAttnLayer, GdnShared, dev  # noqa: E402
from tt.weights import WeightLoader, load_embed  # noqa: E402

EPS = 1e-6


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def back(t, md):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()


def golden(L, li, h, conv_state, rec, B):
    """fp32 reference of the attention half for the first B rows. conv_state [2,3,32,4096] / rec [2,32,16,128,128]
    are per-chip local (chip c: qk heads 8c.., v heads 16c..)."""
    c = L.cfg
    pa = f"layers.{li}.attn_hyper_connection."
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

    pf = f"layers.{li}.linear_attn."
    Wqkv = L.raw(pf + "in_proj_qkv.weight").float()
    Wz = L.raw(pf + "in_proj_z.weight").float()
    Wb = L.raw(pf + "in_proj_b.weight").float()
    Wa = L.raw(pf + "in_proj_a.weight").float()
    cw = L.raw(pf + "conv1d.weight").float()[:, 0, :]
    A_log = L.raw(pf + "A_log").float()
    dt_bias = L.raw(pf + "dt_bias").float()
    gnw = L.raw(pf + "norm.weight").float()
    Wout = L.raw(pf + "out_proj.weight").float()
    if os.environ.get("GQ") == "1":  # emulate the device's formats: bfp8 projection weights ([K, N] tiles), bf16 x

        def q8(w):
            t = ttnn.from_torch(w.T.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            return ttnn.to_torch(t).float().T.contiguous()

        Wqkv, Wz, Wout = q8(Wqkv), q8(Wz), q8(Wout)  # b|a stay bf16
        xa = xa.bfloat16().float()
    y = torch.zeros(T, 2048)
    o_chips, S_chips, cs_chips = [], [], []
    for ch in range(2):
        qi = torch.arange(1024 * ch, 1024 * ch + 1024)
        idx = torch.cat([qi, 2048 + qi, 4096 + torch.arange(2048 * ch, 2048 * ch + 2048)])
        hs = slice(16 * ch, 16 * ch + 16)
        xq = xa @ Wqkv[idx].T
        z = xa @ Wz[2048 * ch : 2048 * ch + 2048].T
        bb = xa @ Wb[hs].T
        aa = xa @ Wa[hs].T
        hist = torch.cat([conv_state[ch], xq[None]], 0)
        yy = F.silu(sum(cw[idx, i][None, :] * hist[i] for i in range(4)))
        q = l2norm(yy[:, :1024].view(T, 8, 128)).repeat_interleave(2, 1) * 128**-0.5
        k = l2norm(yy[:, 1024:2048].view(T, 8, 128)).repeat_interleave(2, 1)
        v = yy[:, 2048:].view(T, 16, 128)
        beta = torch.sigmoid(bb)
        gg = -A_log[hs].exp() * F.softplus(aa + dt_bias[hs])
        o = torch.zeros(T, 16, 128)
        Sn = rec[ch].clone()
        for b in range(B):
            ob, Sb = gdn_recurrent(q[b : b + 1], k[b : b + 1], v[b : b + 1], gg[b : b + 1], beta[b : b + 1], rec[ch, b])
            o[b] = ob[0]
            Sn[b] = Sb
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS) * gnw
        o = (o * torch.sigmoid(z.view(T, 16, 128))).reshape(T, 2048)
        y += o @ Wout[:, 2048 * ch : 2048 * ch + 2048].T
        o_chips.append(o)
        S_chips.append(Sn)
        cs_chips.append(hist[1:])
    hn = (h.view(T, 4, 2048) + y[:, None, :] * inj[:, :, None]).reshape(T, 8192)
    return dict(xa=xa, inj=inj, o=o_chips, y=y, hn=hn, S=S_chips, cs=cs_chips)


def main():
    B = int(os.environ.get("B", "1"))
    li = int(os.environ.get("LI", "0"))
    nrep = int(os.environ.get("NREP", "10"))
    torch.manual_seed(0)
    h = torch.zeros(32, 8192)
    h[:B] = torch.randn(B, 8192) * torch.linspace(0.2, 3.0, 8192)
    h = h.bfloat16().float()
    conv_state = (torch.randn(2, 3, 32, 4096) * 0.5).bfloat16().float()
    rec = torch.randn(2, 32, 16, 128, 128) * 0.02

    md = open_q4_mesh(0)
    try:
        L = WeightLoader(md)
        emb_kw = {}
        if os.environ.get("EMB", "0") == "1":
            toks = torch.randint(0, 248320, (32,), dtype=torch.int32)
            toks[B:] = 0
            e = L.raw("embed_tokens.weight")[toks.long()].float()
            h = torch.cat([e] * 4, dim=1)
            emb_kw = dict(
                # rows >= B hold garbage on the served path (the LM head leaves them unwritten): 0xFFFFFFFF here,
                # the kernel clamps ids >= VOCAB to 0 (the golden uses 0)
                tokens=ttnn.from_torch(
                    torch.where(torch.arange(32) < B, toks, torch.full_like(toks, -1)).reshape(1, 32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=md,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(md),
                ),
                emb_table=load_embed(L),
            )
        gold = golden(L, li, h, conv_state, rec, B)
        sh = GdnShared(md)
        HXT = ttnn.float32 if os.environ.get("QWEN4_HX_FP32", "1") == "1" else ttnn.bfloat16
        hin = dev(torch.cat([h, h]), md, HXT, shard=True)
        hout = dev(torch.zeros(64, 8192), md, HXT, shard=True)
        S = dev(rec.reshape(2 * 32 * 16 * 128, 128), md, ttnn.float32, shard=True)
        cs = dev(conv_state.reshape(2 * 96, 4096), md, shard=True)
        # MASK=1: random active-slot mask (slot 0 always active); inactive slots must keep S and conv rows bit-identical
        act = torch.ones(32, dtype=torch.bool)
        if os.environ.get("MASK", "0") == "1" or os.environ.get("MASKN"):
            act = torch.rand(32, generator=torch.Generator().manual_seed(1)) < 0.5
            act[0] = True
            if os.environ.get("MASKN"):  # MASKN=n: the first n slots active
                act = torch.arange(32) < int(os.environ["MASKN"])
            at = active_tensor(md)
            write_active(at, act.tolist(), md)
            emb_kw["active"] = at
            print("active slots:", [i for i in range(32) if act[i]])
        lay = GdnAttnLayer(sh, L, li, B, S, cs, hin, hout, **emb_kw)
        t = dict(lay.t)
        mpd, la = lay.progs[0]
        mpd1 = lay.progs[1][0]
        io = lay.io
        if os.environ.get("RES_SELF", "0") == "1":
            # resident HC blob linked to itself: a warm-up run leaves the blob in L1, the state is restored, and the
            # checked run reads the blob from L1
            from tt.fused.gdn_layer import link_resident

            print("resident blob self-links:", link_resident([lay, lay]))
            mpd, la = lay.progs[0]
            mpd1 = lay.progs[1][0]
            ttnn.generic_op(io, mpd)
            ttnn.synchronize_device(md)
            sm = ttnn.ShardTensorToMesh(md, dim=0)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    rec.reshape(2 * 32 * 16 * 128, 128), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=sm
                ),
                S,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    conv_state.reshape(2 * 96, 4096), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sm
                ),
                cs,
            )
        t0 = time.time()
        ttnn.generic_op(io, mpd)
        ttnn.synchronize_device(md)
        print(f"first run (incl. compile) {time.time()-t0:.1f} s")
        ts = ts_read(t["ts"], md)
        for c in range(2):
            hit = int((ts[c, :64, 0, 40] > ts[c, :64, 0, 0]).sum())
            fill = int((ts[c, :64, 0, 42] > ts[c, :64, 0, 0]).sum())
            print(f"chip{c}: resident blob hits {hit}/64, refills {fill}/64")
        bad = la.check(ts[0, :, 0, 192:256])
        print("CB placement:", "OK" if not bad else f"{len(bad)} mismatches, e.g. {bad[:5]}")

        hout = back(t["hout"], md).view(2, 32, 8192)
        dbgx = back(t["dbgx"], md).view(2, 32, 2048)
        dbgo = back(t["dbgo"], md).view(2, 32, 2048)
        S = back(t["S"], md).view(2, 32, 16, 128, 128)
        cs = back(t["cs"], md).view(2, 3, 32, 4096)
        if os.environ.get("DUMP"):  # bit-identity checks across kernel changes
            torch.save(dict(hout=hout, S=S, cs=cs), os.environ["DUMP"])
        ok = True
        A = [b for b in range(B) if act[b]]  # rows checked against the golden (active, < B)
        for c in range(2):
            px = pcc(dbgx[c, :B], gold["xa"][:B])
            po = pcc(dbgo[c, A], gold["o"][c][A])  # inactive users run no state step: their out rows are don't-care
            ph = pcc(hout[c, A] - h[A], gold["hn"][A] - h[A])
            ps = pcc(S[c, A], gold["S"][c][A])
            cse = (cs[c][:, A] - gold["cs"][c][:, A]).abs().max().item()  # rows >= B are not defined
            if not act.all():
                ina = ~act
                s_same = torch.equal(S[c, ina], rec[c, ina])
                c_same = torch.equal(cs[c][:, ina], conv_state[c][:, ina])
                print(f"chip{c}: inactive slots bit-identical: S {s_same}, conv {c_same}")
                ok &= s_same and c_same
            print(
                f"chip{c}: mixed x pcc {px:.6f} | gdn out pcc {po:.6f} | state pcc {ps:.7f} | conv maxabs {cse:.4f} | "
                f"hyper delta pcc {ph:.6f} maxabs {(hout[c,:B]-gold['hn'][:B]).abs().max():.4f}"
            )
            ok &= px > 0.9999 and po > 0.999 and ps > 0.99999 and ph > 0.999
        if os.environ.get("SAVE"):
            torch.save(
                dict(S=S[:, :B], gS=torch.stack(gold["S"])[:, :B], rec=rec[:, :B], dbgx=dbgx, xa=gold["xa"]),
                os.environ["SAVE"],
            )
            for c in range(2):
                pu = [round(pcc(S[c, b], gold["S"][c][b]), 7) for b in A]
                print(f"chip{c} per-user state pcc min {min(pu)} at {A[pu.index(min(pu))]}; worst 4:", sorted(pu)[:4])
                ph_ = [round(pcc(S[c, :B, hh], gold["S"][c][:B, hh]), 7) for hh in range(16)]
                print(f"chip{c} per-head state pcc:", ph_)
        same = (hout[0, A] - hout[1, A]).abs().max().item()
        print(f"chips identical hyper out: maxabs diff {same}")
        print("PASS" if ok and same == 0 else "FAIL")

        if nrep:
            # state is mutated by each run; timing only
            t0 = time.time()
            for i in range(nrep):
                ttnn.generic_op(io, mpd1 if i % 2 == 0 else mpd)
            ttnn.synchronize_device(md)
            print(f"avg wall {(time.time()-t0)/nrep*1e6:.1f} us (untraced, incl. dispatch)")
            ts = ts_read(t["ts"], md)
            for c in range(2):
                st = ts[c]
                t0c = st[:, 0, 0].min()
                r = lambda v: int(v - t0c)
                print(
                    f"chip{c} ticks: HC mix weights {r(st[HC,0,1].max())}, bin sent {r(st[HC,1,1].max())}, "
                    f"proj w ready {r(st[PROJ,0,2].max())}, xf all {r(st[PROJ,0,3].max())}, proj sent {r(st[PROJ,1,2].max())}, "
                    f"gdn x {r(st[GDN,0,2].max())}, gdn conv {r(st[GDN,1,1].max())}, gdn S done {r(st[GDN,1,2].max())}, "
                    f"gdn out sent {r(st[GDN,1,3].max())}, of all {r(st[HC,0,4].max())}, yp sent {r(st[HC,1,3].max())}, "
                    f"AR links {r(st[HUB,0,2])}/{r(st[HUB,1,2])}, rr {r(st[HC,0,5].max())}, hn written {r(st[HC,1,4].max())}"
                )
                LD = LEAD
                print(
                    f"  mix: HC ss sent {r(st[HC,1,10].max())}, leaders ssr {r(st[LD,0,10].max())}, hub ssr {r(st[HUB,0,10])}, "
                    f"hub r mcast {r(st[HUB,1,10])}, HC r {r(st[HC,0,11].max())}, HC dp sent {r(st[HC,1,11].max())}, "
                    f"leaders dpr {r(st[LD,0,12].max())}, hub dpr {r(st[HUB,0,12])}, hub h mcast {r(st[HUB,1,1])}, HC h {r(st[HC,0,13].max())}; "
                    f"hub of mcast {r(st[HUB,1,4])}, hub go {r(st[HUB,0,14])}, gdn out ready {r(st[GDN,1,4].max())}, hub xf mcast {r(st[HUB,1,3])}, proj-only w ready {r(st[64:93,0,2].max())}, gdn consts {r(st[GDN,0,1].max())}; "
                    f"core starts min/max {r(st[:,0,0].min())}/{r(st[:,0,0].max())}, "
                    f"HC wo in (wo_late) {r(st[HC,0,6].max())}, HC xf in {r(st[HC,0,3].max())}, "
                    f"proj-only xf in {r(st[64:93,0,3].max())}"
                    + "\n    wp ready by group: HC 0-5 %d, HC 6-63 %d (min %d), proj-only 64-91 %d, core 92 %d"
                    % (
                        r(st[0:6, 0, 2].max()),
                        r(st[6:64, 0, 2].max()),
                        r(st[6:64, 0, 2].min()),
                        r(st[64:92, 0, 2].max()),
                        r(st[92, 0, 2]),
                    )
                )
                print(
                    "    proj TRISC in med/max %d/%d, done med/max %d/%d; "
                    % (
                        r(np.median(st[PROJ, 1, 110])),
                        r(st[PROJ, 1, 110].max()),
                        r(np.median(st[PROJ, 1, 111])),
                        r(st[PROJ, 1, 111].max()),
                    )
                    + "HC wp flushed min/max %d/%d, HC h max %d, hub xf mcast %d"
                    % (r(st[HC, 0, 7].min()), r(st[HC, 0, 7].max()), r(st[HC, 0, 13].max()), r(st[HUB, 1, 3]))
                )
            np.save(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", f"gdn_layer_ts_B{B}.npy"), ts
            )
            g0 = GDN[0]
            tt_ = ts[0, g0, 1, 100:140].astype("int64")
            base_ = tt_[0]
            names = {0: "start", 1: "conv", 2: "qknorm", 3: "gates", 4: "users", 5: "outnorm"}
            print("GDN core 0 TRISC (ticks from conv start):", {names[i]: int(tt_[i] - base_) for i in range(6)})
            print("  user 0 phases:", [int(tt_[20 + k] - base_) for k in range(1, 10)])
            print("  S-update batch (unpack-thread stamps):", [int(tt_[31 + k] - tt_[30 + k]) for k in range(7)])
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
