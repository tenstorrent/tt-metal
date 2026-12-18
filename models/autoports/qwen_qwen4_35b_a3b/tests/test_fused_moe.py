# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused MoE stage (kernels/moe.hpp, kernels/test_moe.cpp) against torch fp32 with real weights.

env: B (users, default 1), LAYER (0), XM=rand|golden (rand: bf16 N(0, 0.5); golden: rows of the fp32 reference
dump short.pt L{li}.moe_in), R (expert cores per DRAM bank, 3), KB (gate/up block k-steps, 16), GU_NBLK (gate/up ring
blocks, 8), NREP (timed runs, 5).
Checks: device routing ids == fp32 torch ids on rows without a near-tie; output (chip0 + chip1 partials) PCC vs torch
with the device's own routing and with forced routing (torch ids given to the device).
"""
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
from tt.fused.common import CBAlloc, all_cores, const_tiles, core, crs, tile_row_tensor, ts_read, ts_tensor  # noqa
from tt.weights import WeightLoader, load_moe  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/test_moe.cpp"
GOLDENS = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/short.pt"
TICK_NS = 1 / 1.35
TIE = float(os.environ.get("TIE", "3e-3"))
HUB = (9, 9)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def torch_moe(L, li, x, ids=None):
    """fp32 reference on bf16-valued x [B, 2048]. Returns out, ids, logits, per-chip partials."""
    pf = f"layers.{li}.mlp."
    gate = L.raw(pf + "gate.weight").float()
    rl = x @ gate.T
    probs = torch.softmax(rl, -1)
    if ids is None:
        ids = probs.topk(8, -1).indices
    w = probs.gather(1, ids)
    w = w / w.sum(-1, keepdim=True)
    gu = L.raw(pf + "experts.gate_up_proj")
    dn = L.raw(pf + "experts.down_proj")
    sg = L.raw(pf + "shared_expert.gate_proj.weight").float()
    su = L.raw(pf + "shared_expert.up_proj.weight").float()
    sd = L.raw(pf + "shared_expert.down_proj.weight").float()
    sgate = torch.sigmoid(x @ L.raw(pf + "shared_expert_gate.weight").float().T)
    parts = []
    for c in range(2):
        sl = slice(256 * c, 256 * c + 256)
        out = (F.silu(x @ sg[sl].T) * (x @ su[sl].T)) @ sd[:, sl].T * sgate
        for e in torch.unique(ids).tolist():
            tok, slot = torch.where(ids == e)
            g = x[tok] @ gu[e, sl].float().T
            u = x[tok] @ gu[e, 512 + 256 * c : 512 + 256 * c + 256].float().T
            y = (F.silu(g) * u) @ dn[e][:, sl].float().T
            out.index_add_(0, tok, y * w[tok, slot, None])
        parts.append(out)
    return parts[0] + parts[1], ids, rl, parts


def build_program(md, t, B, forced, R, KB, NBLK, DEPTH):
    phys = md.worker_core_from_logical_core
    pall = [phys(core(i)) for i in range(110)]
    print(
        "phys x of logical columns:",
        [pall[i].x for i in range(11)],
        "phys y of rows:",
        [pall[11 * i].y for i in range(10)],
    )

    def ncores_in(p0, p1):  # worker cores inside a physical rectangle (non-worker columns may lie between)
        return sum(p0.x <= p.x <= p1.x and p0.y <= p.y <= p1.y for p in pall)

    cores_all = all_cores()
    # ---- roles
    dram = md.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
    offs = [(0, 0), (1, 0), (0, 1), (1, 1)][:R]
    exp = {}  # (b, r) -> logical (x, y)
    for b_ in range(8):
        x0, y0 = dram[b_].x, dram[b_].y
        for r_, (dx, dy) in enumerate(offs):
            exp[(b_, r_)] = (x0 + dx, y0 + dy)
    exp_xy = set(exp.values())
    assert len(exp_xy) == 8 * R
    router = {}
    for y in range(10):
        for x in range(2, 6):
            idx = y * 4 + (x - 2)
            if idx < 36:
                router[idx] = (x, y)
    assert not (set(router.values()) & exp_xy) and HUB not in exp_xy and HUB not in router.values()
    exp_cols = sorted({x for x, _ in exp_xy})
    assert exp_cols in ([0, 1, 6, 7], [0, 6]), exp_cols
    rects = []
    for xa in (0, 6):
        xb = xa + (1 if R > 1 else 0)
        p0, p1 = phys(ttnn.CoreCoord(xa, 0)), phys(ttnn.CoreCoord(xb, 9))
        rects += [p0.x, p0.y, p1.x, p1.y, ncores_in(p0, p1)]

    # ---- CBs: shared ones on all cores first, then role-specific subsets
    hub_c = crs([ttnn.CoreCoord(*HUB)])
    rt_c = crs([ttnn.CoreCoord(*xy) for xy in router.values()])
    rh_c = crs([ttnn.CoreCoord(*xy) for xy in list(router.values()) + [HUB]])
    ex_c = crs([ttnn.CoreCoord(*xy) for xy in exp_xy])
    cb = CBAlloc(cores_all)
    spec = [
        ("xm", "bf16", 64, None),
        ("cst", "bf16", 33, None),
        ("W", "fp32", 9, None),
        ("rt", "bf16", 1, None),
        ("pin", "fp32", R, None),
        ("out", "bf16", 1, None),
        ("ts", "bf16", 2, None),
        ("lg", "fp32", 9, rh_c),
        ("wr", "bf16", 16, rt_c),
        ("rpo", "fp32", 1, rt_c),
        ("rq", "fp32", 3, rt_c),
        ("sel", "fp32", 1, hub_c),
        ("ws", "fp32", 1, hub_c),
        ("p", "fp32", 1, hub_c),
        ("s", "fp32", 1, hub_c),
        ("fid", "bf16", 1, hub_c),
        ("tok", "bf16", 1, hub_c),
        ("tok2", "bf16", 1, hub_c),
        ("ido", "bf16", 1, hub_c),
        ("tk", "bf16", 8, rh_c),
        ("tks", "bf16", 1, rt_c),
        ("gu", "bfp8", NBLK * 2 * KB, ex_c),
        ("dn", "bfp8", 3 * 64, ex_c),
        ("h", "bf16", 2, ex_c),
        ("hx", "bf16", 4 * 8, ex_c),
        ("acc", "fp32", 16, ex_c),
        ("po", "fp32", 8, ex_c),
    ]
    tb = {"bf16": 2048, "fp32": 4096, "bfp8": 1088}
    l1 = {"all": 0, "router": 0, "hub": 0, "exp": 0}
    for name, fmt, n, cr in spec:
        cb.add(name, fmt, n, cr)
        sz = tb[fmt] * n
        if cr is None:
            for k in l1:
                l1[k] += sz
        elif cr is rh_c:
            l1["router"] += sz
            l1["hub"] += sz
        elif cr is rt_c:
            l1["router"] += sz
        elif cr is hub_c:
            l1["hub"] += sz
        else:
            l1["exp"] += sz
    print("CB L1 per core (KB):", {k: round(v / 1024, 1) for k, v in l1.items()})
    sems = {
        "sem_xm": 0,
        "sem_rp": 1,
        "sem_rl": 2,
        "sem_rw": 3,
        "sem_po": 4,
        "sem_cnt0": 5,
        "sem_crd0": 9,
        "sem_rq": 13,
        "sem_tk": 14,
    }
    n_sems = 15
    hubp = phys(ttnn.CoreCoord(*HUB))
    common = [
        t["xm"].buffer_address(),
        t["Wr"].buffer_address(),
        t["Wsgu"].buffer_address(),
        t["Wsd"].buffer_address(),
        t["Wegu"].buffer_address(),
        t["Wed"].buffer_address(),
        t["cst"].buffer_address(),
        t["fid"].buffer_address(),
        t["out"].buffer_address(),
        t["ids"].buffer_address(),
        t["lg"].buffer_address(),
        t["ts"].buffer_address(),
        B,
        int(forced),
        R,
        hubp.x,
        hubp.y,
    ] + rects
    dm_rt, tr_rt = [], []
    inv_exp = {v: k for k, v in exp.items()}
    inv_rt = {v: k for k, v in router.items()}
    for i in range(110):
        x, y = i % 11, i // 11
        c = core(i)
        b_, r_ = inv_exp.get((x, y), (0, 0))
        peers, hct = [], []
        for p in range(8):
            q = phys(ttnn.CoreCoord(*exp[(p, r_)])) if (x, y) in inv_exp else hubp
            peers += [q.x, q.y]
        if (x, y) in inv_rt:  # router: peer[0] = the q = 0 core of the same N tile
            q = phys(ttnn.CoreCoord(2, inv_rt[(x, y)] // 4))
            peers[0:2] = [q.x, q.y]
        for m in range(8):
            q = phys(core(b_ + 8 * m))
            hct += [q.x, q.y]
        xr = [0] * 20
        col = None
        if x in exp_cols:  # expert column: rows 0..7 read 8 xm tiles each, loopback-multicast down rows 0..9
            col, nt, t0, last = (0, 9), 8, 8 * y, 7
        elif 2 <= x <= 5:  # router column q = x - 2: rows 0..7 read 2 tiles of K quarter q each, rows 0..8
            col, nt, t0, last = (0, 8), 2, 16 * (x - 2) + 2 * y, 7
        if col and y <= col[1]:
            xr[0] = last + 1
            if y <= last:
                xr[1], xr[2] = t0, nt
            p0, p1 = phys(ttnn.CoreCoord(x, col[0])), phys(ttnn.CoreCoord(x, col[1]))
            xr[3:8] = [p0.x, p0.y, p1.x, p1.y, ncores_in(p0, p1)]
            for k_, (ya, yb) in enumerate([(col[0], y - 1), (y + 1, col[1])]):
                if ya <= yb:
                    p0, p1 = phys(ttnn.CoreCoord(x, ya)), phys(ttnn.CoreCoord(x, yb))
                    xr[8 + 5 * k_ : 13 + 5 * k_] = [p0.x, p0.y, p1.x, p1.y, ncores_in(p0, p1)]
        ridx = inv_rt.get((x, y), 0)
        dm_rt.append((c, [i, i if i < 64 else 0, ridx, b_, r_] + peers + hct + xr))
        tr_rt.append((c, [ridx, r_]))
    named = cb.named_args() + list(sems.items()) + [("gu_kb", KB), ("gu_nblk", NBLK), ("gu_depth", DEPTH)]
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for n_ in ("rq", "lg", "sel", "acc", "pin"):
        modes[cb.ids[n_]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    cfg.unpack_to_dest_mode = modes
    ukd = UnifiedKernelDescriptor(
        kernel_source=KSRC,
        core_ranges=cores_all,
        ncrisc_named_compile_time_args=named,
        brisc_named_compile_time_args=named,
        trisc_named_compile_time_args=named,
        ncrisc_common_runtime_args=common,
        brisc_common_runtime_args=common,
        trisc_common_runtime_args=[R],
        trisc_compute_config=cfg,
        unified_compile_time_core_descriptors=[
            UnifiedCompileTimeCoreDescriptor("is_router", rt_c, 1, 0),
            UnifiedCompileTimeCoreDescriptor("is_hub", hub_c, 1, 0),
            UnifiedCompileTimeCoreDescriptor("is_exp", ex_c, 1, 0),
            UnifiedCompileTimeCoreDescriptor("is_hc", crs([core(j) for j in range(64)]), 1, 0),
        ],
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=dm_rt, brisc_args=dm_rt, trisc_args=tr_rt
        ),
    )
    sem_descs = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores_all, initial_value=0) for i in range(n_sems)]
    prog = ttnn.ProgramDescriptor(kernels=ukd.get_kernel_descriptors().kernels, cbs=cb.descs, semaphores=sem_descs)
    roles = dict(exp=exp, router=router)
    return prog, roles


def u32_tensor(v, md):
    x = ttnn.from_torch(
        v.to(torch.int32).reshape(1, 256),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def report_ts(ts, roles, U, B):
    """ts: [chip, core, risc, 256] ticks."""
    lines = []
    for c in range(ts.shape[0]):
        a = ts[c].astype(np.float64)
        st = a[:, :, 0]
        t0 = st[st > 0].min()

        def us(v):
            return (v - t0) * TICK_NS / 1000

        def mx(cores, risc, slot):
            v = [a[i, risc, slot] for i in cores if a[i, risc, slot] > 0]
            return us(max(v)) if v else float("nan")

        def mn(cores, risc, slot):
            v = [a[i, risc, slot] for i in cores if a[i, risc, slot] > 0]
            return us(min(v)) if v else float("nan")

        exp_i = [y * 11 + x for (x, y) in roles["exp"].values()]
        rt_i = [y * 11 + x for (x, y) in roles["router"].values()]
        hub_i = [HUB[1] * 11 + HUB[0]]
        hc_i = list(range(64))
        end = us(a[:, :, 250].max())
        d = dict(
            xm_ready=mx(exp_i + rt_i, 0, 1),
            router_sent=mx(rt_i, 1, 2),
            hub_logits=mx(hub_i, 0, 2),
            topk_nc=mx(hub_i, 0, 6),
            topk_done=mx(hub_i, 1, 4),
            ids_mcast=mx(hub_i, 1, 5),
            W_mcast=mx(hub_i, 1, 6),
            exp_ids_min=mn(exp_i, 0, 3),
            exp_ids_max=mx(exp_i, 0, 3),
            gu_reads_done_min=mn(exp_i, 1, 7),
            gu_reads_done_max=mx(exp_i, 1, 7),
            partials_sent_min=mn(exp_i, 1, 8),
            partials_sent_max=mx(exp_i, 1, 8),
            out_written=mx(hc_i, 1, 9),
            end=end,
        )
        lines.append(f"chip{c}: " + " ".join(f"{k}={v:.2f}" for k, v in d.items()))
        if c == 0:
            res = d
    return lines, res


def main():
    B = int(os.environ.get("B", "1"))
    li = int(os.environ.get("LAYER", "0"))
    R = int(os.environ.get("R", "3"))
    KB = int(os.environ.get("KB", "16"))
    NBLK = int(os.environ.get("GU_NBLK", "8"))
    DEPTH = int(os.environ.get("GU_DEPTH", "1"))
    NREP = int(os.environ.get("NREP", "5"))
    xm_src = os.environ.get("XM", "rand")
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    ok = True
    try:
        L = WeightLoader(md)
        t0 = time.time()
        W = load_moe(L, li)
        print(f"weights loaded in {time.time()-t0:.1f} s")
        torch.manual_seed(0)
        x = torch.zeros(32, 2048)
        if xm_src == "golden":
            g = torch.load(GOLDENS, map_location="cpu", weights_only=False)["dump"][f"L{li}.moe_in"]
            rows = torch.linspace(0, g.shape[0] - 1, B).long()
            x[:B] = g[rows]
        else:
            x[:B] = torch.randn(B, 2048) * 0.5
        x = x.bfloat16().float()
        ref, ref_ids, ref_lg, _ = torch_moe(L, li, x[:B])
        srt = ref_lg.sort(-1, descending=True).values
        gap = srt[:, 7] - srt[:, 8]
        t = dict(W)
        t["xm"] = tile_row_tensor(x, "bf16", md)
        t["cst"] = tile_row_tensor(const_tiles(), "bf16", md)
        fid = torch.zeros(32, 8, dtype=torch.int32)
        fid[:B] = ref_ids.to(torch.int32)
        t["fid"] = u32_tensor(fid, md)
        t["ids"] = u32_tensor(torch.zeros(256, dtype=torch.int32), md)
        t["out"] = tile_row_tensor(torch.zeros(32, 2048), "bf16", md)
        t["lg"] = tile_row_tensor(torch.zeros(32, 288), "fp32", md)
        t["ts"] = ts_tensor(md)
        io = [t[k] for k in ("xm", "Wr", "Wsgu", "Wsd", "Wegu", "Wed", "cst", "fid", "ids", "out", "lg", "ts")]

        def run(forced, nrep=1):
            prog, roles = build_program(md, t, B, forced, R, KB, NBLK, DEPTH)
            t1 = time.time()
            for _ in range(nrep):
                ttnn.generic_op(io, prog)
            ttnn.synchronize_device(md)
            dt = (time.time() - t1) / nrep
            out = ttnn.to_torch(t["out"], mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float().view(2, 32, 2048)
            ids = ttnn.to_torch(t["ids"], mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).view(2, 32, 8)
            lg = ttnn.to_torch(t["lg"], mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float().view(2, 32, 288)
            return out, ids, lg, roles, dt

        for forced in (False, True):
            out, ids, lg, roles, dt = run(forced)
            tag = "forced" if forced else "device-routing"
            same_chips = torch.equal(ids[0, :B], ids[1, :B]) and torch.equal(lg[0, :B], lg[1, :B])
            if not forced:
                # where does the logit error come from? emulate tf32 truncation of the 4 K-quarter partials
                gw = L.raw(f"layers.{li}.mlp.gate.weight").float()
                parts = [x[:B, 512 * q : 512 * q + 512] @ gw[:, 512 * q : 512 * q + 512].T for q in range(4)]
                tf = [(p_.view(torch.int32) & ~0x1FFF).view(torch.float32) for p_ in parts]
                e_dev = lg[0, :B, :256] - ref_lg
                print(
                    f"  logits: max|ref| {ref_lg.abs().max():.3f} | dev-ref max {e_dev.abs().max():.2e} | "
                    f"dev - tf32(partials) sum max {(lg[0, :B, :256] - sum(tf)).abs().max():.2e} | "
                    f"per-tile maxerr {[round(e_dev[:, 32*i:32*i+32].abs().max().item(), 6) for i in range(8)]}"
                )
            dev_ids = ids[0, :B].long()
            lg_err = (lg[0, :B, :256] - ref_lg).abs().max().item()
            sg_err = (lg[0, :B, 256] - x[:B] @ L.raw(f"layers.{li}.mlp.shared_expert_gate.weight").float()[0]).abs()
            match = torch.tensor(
                [set(dev_ids[i].tolist()) == set(ref_ids[i].tolist()) for i in range(B)], dtype=torch.bool
            )
            # near-tie: 8th/9th fp32 logit gap below 2x the measured device logit error bound (FPU partial sums
            # are rounded to ~tf32 before the fp32 DEST accumulation: max |err| ~1.5e-3 at |logit| <= 2)
            tie = gap < TIE
            full = out[0, :B] + out[1, :B]
            if forced:
                gold = ref
            else:
                gold, _, _, _ = torch_moe(L, li, x[:B], ids=dev_ids)
            p = pcc(full, gold)
            p_ref = pcc(full, ref)
            rel = ((full - gold).norm() / gold.norm()).item()
            print(
                f"[{tag}] B={B} chips bit-identical routing+logits: {same_chips} | logits maxerr {lg_err:.2e} "
                f"shared-gate logit maxerr {sg_err.max().item():.2e} | ids match fp32 {int(match.sum())}/{B} "
                f"(near-tie rows {int(tie.sum())}, mismatches on non-tie rows {int((~match & ~tie).sum())}) | "
                f"PCC vs torch(same routing) {p:.6f} rel {rel:.4f} | PCC vs fp32 ref {p_ref:.6f} | "
                f"first-run wall {dt*1e3:.1f} ms"
            )
            ok &= p >= 0.999 and same_chips and (forced or int((~match & ~tie).sum()) == 0)
        sweep = os.environ.get("SWEEP")
        if sweep:  # timing only: "R:KB:NBLK:DEPTH,..."
            for cfg_s in sweep.split(","):
                R, KB, NBLK, DEPTH = map(int, cfg_s.split(":"))
                out, ids, lg, roles, dt = run(False, NREP)
                full = out[0, :B] + out[1, :B]
                lines, d = report_ts(ts_read(t["ts"], md), roles, 0, B)
                print(f"SWEEP R={R} KB={KB} NBLK={NBLK} DEPTH={DEPTH}: pcc {pcc(full, ref):.5f} | {lines[0]}")
            R = int(os.environ.get("R", "3"))
            KB = int(os.environ.get("KB", "16"))
            NBLK = int(os.environ.get("GU_NBLK", "8"))
            DEPTH = int(os.environ.get("GU_DEPTH", "1"))
        # timing (device routing)
        out, ids, lg, roles, dt = run(False, NREP)
        ts = ts_read(t["ts"], md)
        np.save(os.path.join(MODEL, "logs", f"moe_ts_B{B}.npy"), ts)
        U = len(torch.unique(ids[0, :B]))
        lines, d = report_ts(ts, roles, U, B)
        for ln in lines:
            print(ln)
        nbytes = 576 * 2048 + (1 + U) * 1536 * 1088
        print(
            f"B={B} union experts U={U}: bytes/chip {nbytes/1e6:.2f} MB, floor {nbytes/512e3:.1f} us @512 GB/s, "
            f"{nbytes/480e3:.1f} us @480 GB/s | measured (stamps, chip0) {d['end']:.1f} us = "
            f"{d['end']/(nbytes/480e3):.2f}x of 480-floor | wall/program (untraced) {dt*1e6:.0f} us"
        )
        print("PASS" if ok else "FAIL")
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
