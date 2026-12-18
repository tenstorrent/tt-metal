# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused GDN decode layer, attention half (HC mix -> qkvzab proj -> GDN -> out-proj ->
2-chip all-reduce -> HC combine), one program per chip, against torch fp32 with real layer weights.
Env: B (users), LI (layer, default 0), NREP (timed reruns)."""
import os
import sys
import time

import torch
import torch.nn.functional as F

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from qwen4_ref import gdn_recurrent, l2norm  # noqa: E402
from tt.fused.common import LayoutAlloc, const_tiles, core, crs, f32_bits, ts_read, ts_tensor  # noqa: E402
from tt.fused.pack import balanced_banks, pack_blobs, tiles_of  # noqa: E402
from tt.weights import WeightLoader, load_gdn, load_hc  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/gdn_layer.cpp"
EPS = 1e-6
HC = list(range(64))
LEAD = list(range(0, 64, 8))
HUB = 109
PROJ = list(range(93))
GDN = list(range(93, 109))
HCR = list(range(66))  # rectangle (0,0)-(10,5)
XFR = list(range(99))  # rectangle (0,0)-(10,8)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def dev(t, md, fmt=ttnn.bfloat16, shard=False, layout=ttnn.TILE_LAYOUT):
    mapper = ttnn.ShardTensorToMesh(md, dim=0) if shard else ttnn.ReplicateTensorToMesh(md)
    x = ttnn.from_torch(t, dtype=fmt, layout=layout, mesh_mapper=mapper)
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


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


def packed_weights(L, li, md):
    """Bank-packed blobs: HC (wd | wu per HC core, replicated), projection (per proj core, per chip),
    out-proj (column j per HC core, per chip). Returns device tensors and first pages per core."""
    pa = f"layers.{li}.attn_hyper_connection."
    wdT = torch.zeros(8192, 288)
    wdT[:, :256] = L.raw(pa + "input_mix_weight_down.weight").float().T
    wdT[:, 256:260] = L.raw(pa + "block_inject_weight.weight").float().T
    td = tiles_of(wdT)  # [256, 9]
    tu = tiles_of(L.raw(pa + "input_mix_weight_up.weight").float().T.contiguous())  # [8, 256]
    hb = []
    for j in HC:
        a = [td[s * 64 + j, n] for s in range(4) for n in range(9)]
        b = [tu[k, s * 64 + j] for s in range(4) for k in range(8)]
        hb.append(torch.stack(a + b))
    hw, p_hw = pack_blobs(hb, balanced_banks([x.shape[0] for x in hb]))
    pf = f"layers.{li}.linear_attn."
    wqkv = L.raw(pf + "in_proj_qkv.weight").float()
    wz = L.raw(pf + "in_proj_z.weight").float()
    wb = L.raw(pf + "in_proj_b.weight").float()
    wa = L.raw(pf + "in_proj_a.weight").float()
    wout = L.raw(pf + "out_proj.weight").float()
    wps, wos = [], []
    for ch in range(2):
        qi = torch.arange(1024 * ch, 1024 * ch + 1024)
        idx = torch.cat([qi, 2048 + qi, 4096 + torch.arange(2048 * ch, 2048 * ch + 2048)])
        wch = torch.cat(
            [wqkv[idx], wz[2048 * ch : 2048 * ch + 2048], wb[16 * ch : 16 * ch + 16], wa[16 * ch : 16 * ch + 16]], 0
        )
        tp = tiles_of(wch.T.contiguous())  # [64, 193]
        pb = []
        for p in PROJ:
            ns = [p + 93 * i for i in range(3) if p + 93 * i < 193]
            pb.append(torch.cat([tp[:, n] for n in ns]))
        if ch == 0:
            bk_p = balanced_banks([x.shape[0] for x in pb])
        wp, p_wp = pack_blobs(pb, bk_p)
        to = tiles_of(wout[:, 2048 * ch : 2048 * ch + 2048].T.contiguous())  # [64, 64]
        ob = [to[:, j] for j in HC]
        if ch == 0:
            bk_o = balanced_banks([x.shape[0] for x in ob])
        wo, p_wo = pack_blobs(ob, bk_o)
        wps.append(wp)
        wos.append(wo)
    t = dict(
        hw=dev(hw, md, ttnn.bfloat8_b),
        wp=dev(torch.cat(wps), md, ttnn.bfloat8_b, shard=True),
        wo=dev(torch.cat(wos), md, ttnn.bfloat8_b, shard=True),
    )
    return t, dict(hw=p_hw, wp=p_wp, wo=p_wo)


def build(md, L, li, t, B, p0, par=0):
    """Program for both chips. t: dict of device tensors."""
    la = LayoutAlloc()
    hcp = HC + [HUB]
    for name, fmt, n, cores in [
        ("xf", "bf16", 64, XFR + [HUB]),
        ("of", "bf16", 64, HCR + [HUB]),
        ("r", "bf16", 4, HCR + [HUB]),
        ("h", "bf16", 8, HCR + [HUB]),
        ("inj", "bf16", 4, HCR + [HUB]),
        ("hcst", "bf16", 12, hcp),
        ("x", "bf16", 4, HC),
        ("nw", "bf16", 4, HC),
        ("wd", "bfp8", 36, HC),
        ("wu", "bfp8", 32, HC),
        ("sq", "fp32", 4, HC),
        ("ss", "fp32", 1, HC),
        ("xn", "bf16", 4, HC),
        ("dp", "fp32", 9, HC),
        ("g", "bf16", 4, HC),
        ("bin", "bf16", 1, HC),
        ("tmp", "bf16", 4, HC),
        ("wo", "bfp8", 64, HC),
        ("yp", "bf16", 1, HC),
        ("rr", "bf16", 1, HC),
        ("ys", "fp32", 1, HC),
        ("yi", "fp32", 4, HC),
        ("hn", "bf16", 4, HC),
        ("ssr", "fp32", 8, LEAD + [HUB]),
        ("dpr", "fp32", 72, LEAD + [HUB]),
        ("ssl", "fp32", 1, LEAD),
        ("dl", "fp32", 9, LEAD),
        ("hs", "fp32", 16, [HUB]),
        ("gg", "bf16", 64, [HUB]),
        ("wp", "bfp8", 192, PROJ),
        ("po", "bf16", 3, PROJ),
        ("pcs", "bf16", 9, PROJ),
        ("pcw", "bf16", 12, PROJ),
        ("py", "fp32", 3, PROJ),
        ("gx", "bf16", 17, GDN),
        ("cst", "bf16", 76, GDN),
        ("adt", "fp32", 2, GDN),
        ("gnw", "bf16", 4, GDN),
        ("gy", "fp32", 12, GDN),
        ("gsq", "fp32", 4, GDN),
        ("rn", "fp32", 2, GDN),
        ("qk", "fp32", 8, GDN),
        ("t", "fp32", 3, GDN),
        ("gb", "fp32", 2, GDN),
        ("qkv0", "fp32", 12, GDN),
        ("t1", "fp32", 2, GDN),
        ("sc", "fp32", 2, GDN),
        ("S", "fp32", 32, GDN),
        ("sv", "fp32", 16, GDN),
        ("vr", "fp32", 4, GDN),
        ("u", "fp32", 4, GDN),
        ("kc", "fp32", 4, GDN),
        ("sn", "fp32", 32, GDN),
        ("snv", "fp32", 16, GDN),
        ("o0", "fp32", 4, GDN),
        ("O", "fp32", 8, GDN),
        ("gtmp", "fp32", 4, GDN),
        ("out", "bf16", 4, GDN),
    ]:
        la.add(name, fmt, n, cores)
    print(f"CB ids {len(la.ids)}, peak L1 for CBs {la.peak_kb():.1f} KB")
    sems = dict(
        sem_ss=0,
        sem_dp=1,
        sem_r=2,
        sem_h=3,
        sem_xf=4,
        sem_gx=5,
        sem_cs=6,
        sem_of=7,
        sem_g=8,
        sem_xg=9,
        sem_wr=10,
        sem_go=11,
        sem_og=12,
    )
    named = la.named_args() + list(sems.items())
    allc = list(range(110))
    cores = crs([core(i) for i in allc])

    def noc(i):
        return md.worker_core_from_logical_core(core(i))

    hc0, hc1 = noc(0), noc(65)
    xf0, xf1 = noc(0), noc(98)
    hub = noc(HUB)
    common = [
        t["hin"],
        t["cst"],
        t["hnw"],
        t["hwd"],
        t["hwu"],
        t["wp"],
        t["wo"],
        t["cs"],
        t["cw"],
        t["adt"],
        t["gnw"],
        t["S"],
        t["hout"],
        t["dbgx"],
        t["dbgo"],
        t["ts"],
    ]
    common = [x.buffer_address() for x in common] + [B, t["rb"].buffer_address() + 2048 * par, t["gsem_addr"][par]]
    common += [hc0.x, hc0.y, hc1.x, hc1.y, len(HCR), xf0.x, xf0.y, xf1.x, xf1.y, len(XFR), hub.x, hub.y]
    assert len(common) == 31
    for h in range(16):
        c = noc(GDN[h])
        common += [c.x, c.y]
    for j in range(64):
        c = noc(j)
        common += [c.x, c.y]
    assert len(common) == 63 + 128
    a0, a1 = noc(0), noc(109)
    common += [a0.x, a0.y, a1.x, a1.y, 110]
    rt = []
    for i in allc:
        lead = noc((i // 8) * 8) if i < 64 else noc(0)
        sib = noc(GDN[(i - 93) & ~1]) if i in GDN else noc(0)
        rt.append(
            (
                core(i),
                [
                    i,
                    lead.x,
                    lead.y,
                    sib.x,
                    sib.y,
                    p0["hw"][i] if i in HC else 0,
                    p0["wp"][i] if i in PROJ else 0,
                    p0["wo"][i] if i in HC else 0,
                ],
            )
        )
    trt = [(core(i), [i]) for i in allc]
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[la.ids["S"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[la.ids["sc"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    roles = [
        UnifiedCompileTimeCoreDescriptor("is_hc", crs([core(i) for i in HC]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_leader", crs([core(i) for i in LEAD]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hub", crs([core(HUB)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_proj", crs([core(i) for i in PROJ]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_gdn", crs([core(i) for i in GDN]), 1, 0),
    ]
    mpd = ttnn.MeshProgramDescriptor()
    for col in range(2):
        coord, other = ttnn.MeshCoordinate(0, col), ttnn.MeshCoordinate(0, 1 - col)
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=cores,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=common,
            brisc_common_runtime_args=common,
            trisc_common_runtime_args=[f32_bits(EPS), B],
            trisc_compute_config=cfg,
            unified_compile_time_core_descriptors=roles,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rt, brisc_args=rt, trisc_args=trt
            ),
            noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
        )
        kr = ukd.get_kernel_descriptors()
        nohub = [i for i in allc if i != HUB]
        sem_cores = dict(
            sem_ss=LEAD + [HUB],
            sem_dp=LEAD + [HUB],
            sem_r=HCR,
            sem_h=HCR,
            sem_xf=XFR,
            sem_gx=GDN,
            sem_cs=GDN,
            sem_of=HCR,
            sem_g=[HUB],
            sem_xg=[HUB],
            sem_wr=[HUB],
            sem_go=nohub,
            sem_og=[HUB],
        )
        sem_d = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=crs([core(c) for c in sem_cores[k]]), initial_value=0)
            for k, i in sems.items()
        ]
        prog = ttnn.ProgramDescriptor(kernels=kr.kernels, cbs=la.descs, semaphores=sem_d)
        g = kr.get_group_by_arg("is_hub", 1)
        src, dst = md.get_fabric_node_id(coord), md.get_fabric_node_id(other)
        hc_ = core(HUB)
        for kidx, link in ((g.ncrisc_kernel_index, 0), (g.brisc_kernel_index, 1)):
            args = prog.kernels[kidx].runtime_args[hc_.x][hc_.y]
            args.extend([int(dst.mesh_id), int(dst.chip_id)])
            args.extend(ttnn.setup_fabric_connection(md, src, dst, link, prog, hc_))
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return mpd, la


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

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        L = WeightLoader(md)
        hcw = load_hc(L, f"layers.{li}.attn_hyper_connection.", f"L{li}.attn_hc")
        gw = load_gdn(L, li)
        gold = golden(L, li, h, conv_state, rec, B)
        gnw = torch.zeros(32, 128)
        gnw[0] = L.raw(f"layers.{li}.linear_attn.norm.weight").float()
        t = dict(
            hin=dev(h, md),
            cst=dev(const_tiles(), md),
            hnw=hcw.nw,
            hwd=hcw.Wd,
            hwu=hcw.Wu,
            wp=gw["Wqkvzab"],
            wo=gw["Wout"],
            cs=dev(conv_state.reshape(2 * 96, 4096), md, shard=True),
            cw=gw["dec_cw"],
            adt=gw["dec_adt"],
            gnw=dev(gnw, md),
            S=dev(rec.reshape(2 * 32 * 16 * 128, 128), md, ttnn.float32, shard=True),
            hout=dev(torch.zeros(64, 8192), md, shard=True),
            dbgx=dev(torch.zeros(64, 2048), md, shard=True),
            dbgo=dev(torch.zeros(64, 2048), md, shard=True),
            ts=ts_tensor(md),
        )
        rb_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs([core(j) for j in HC]), [64, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        t["rb"] = ttnn.from_torch(
            torch.zeros(64 * 64, 32, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=rb_cfg,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        gsems = [ttnn.create_global_semaphore(md, crs([core(j) for j in HC]), 0) for _ in range(2)]
        t["gsem_addr"] = [ttnn.get_global_semaphore_address(g) for g in gsems]
        pw, p0 = packed_weights(L, li, md)
        t.update(hwd=pw["hw"], hwu=pw["hw"], wp=pw["wp"], wo=pw["wo"])
        mpd, la = build(md, L, li, t, B, p0, 0)
        mpd1, _ = build(md, L, li, t, B, p0, 1)
        io = [
            t[k]
            for k in (
                "hin",
                "cst",
                "hnw",
                "hwd",
                "hwu",
                "wp",
                "wo",
                "cs",
                "cw",
                "adt",
                "gnw",
                "S",
                "hout",
                "dbgx",
                "dbgo",
                "ts",
                "rb",
            )
        ]
        t0 = time.time()
        ttnn.generic_op(io, mpd)
        ttnn.synchronize_device(md)
        print(f"first run (incl. compile) {time.time()-t0:.1f} s")
        ts = ts_read(t["ts"], md)
        bad = la.check(ts[0, :, 0, 192:256])
        print("CB placement:", "OK" if not bad else f"{len(bad)} mismatches, e.g. {bad[:5]}")

        hout = back(t["hout"], md).view(2, 32, 8192)
        dbgx = back(t["dbgx"], md).view(2, 32, 2048)
        dbgo = back(t["dbgo"], md).view(2, 32, 2048)
        S = back(t["S"], md).view(2, 32, 16, 128, 128)
        cs = back(t["cs"], md).view(2, 3, 32, 4096)
        ok = True
        for c in range(2):
            px = pcc(dbgx[c, :B], gold["xa"][:B])
            po = pcc(dbgo[c, :B], gold["o"][c][:B])
            ph = pcc(hout[c, :B] - h[:B], gold["hn"][:B] - h[:B])
            ps = pcc(S[c, :B], gold["S"][c][:B])
            cse = (cs[c] - gold["cs"][c]).abs().max().item()
            print(
                f"chip{c}: mixed x pcc {px:.6f} | gdn out pcc {po:.6f} | state pcc {ps:.7f} | conv maxabs {cse:.4f} | "
                f"hyper delta pcc {ph:.6f} maxabs {(hout[c,:B]-gold['hn'][:B]).abs().max():.4f}"
            )
            ok &= px > 0.9999 and po > 0.999 and ps > 0.99999 and ph > 0.999
        same = (hout[0, :B] - hout[1, :B]).abs().max().item()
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
                    f"core starts min/max {r(st[:,0,0].min())}/{r(st[:,0,0].max())}"
                )
            g0 = GDN[0]
            tt_ = ts[0, g0, 1, 100:130].astype("int64")
            base_ = tt_[0]
            names = {0: "start", 1: "conv", 2: "qknorm", 3: "gates", 4: "users", 5: "outnorm"}
            print("GDN core 0 TRISC (ticks from conv start):", {names[i]: int(tt_[i] - base_) for i in range(6)})
            print("  user 0 phases:", [int(tt_[20 + k] - base_) for k in range(1, 10)])
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
