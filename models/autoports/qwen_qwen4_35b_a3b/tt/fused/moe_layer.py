# SPDX-License-Identifier: Apache-2.0
"""Fused MoE decode layer half (kernels/moe_layer.cpp): HC mix (mlp hyper-connection) -> MoE (router, top-8,
routed + shared experts, TP=2 on the expert intermediate dim) -> 2-chip all-reduce over fabric -> HC combine.

MoeLayer(shared, L, li, B, hin, hout) builds the two parity programs of the layer; run(par) launches one (parity 1 is
the default: the attention half of a layer uses parity 0, and consecutive all-reduces must alternate).
See docs/MOE_LAYER.md.
"""
import os

import torch
from tt.fused.common import LayoutAlloc, core, crs, f32_bits
from tt.fused.gdn_layer import RES, dev, res_args, res_new_tag, res_place
from tt.fused.pack import balanced_banks, near_banks, pack_blobs, tiles_of
from tt.fused.pack_key import pack_dir

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/moe_layer.cpp"
EPS = 1e-6
HC = list(range(64))
LEAD = [8 * g + 2 for g in range(8)]  # group leaders: not expert cores (leader CBs + expert CBs do not fit L1)
MHUB = 109  # HC-mix + all-reduce hub (10, 9)
RED = list(range(99, 108))  # down-proj reducers (row 9, x 0..8): one per N tile of the HC down projection
RHUB = 108  # MoE routing hub (9, 9)
HCR = list(range(66))  # rectangle (0,0)-(10,5)
XFR = list(range(99))  # rectangle (0,0)-(10,8): xm multicast (routers + experts + HC)
NPA = 39  # per-core DM args before the fabric args


def lin(x, y):
    return y * 11 + x


def roles(md, R):
    """Expert cores (b, r) near bank b's NOC1-optimal worker, all in rows 0..8 (inside the xm multicast rect)."""
    dram = md.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
    exp = {}
    if R <= 3:
        for b in range(8):
            x0, y0 = dram[b].x, dram[b].y
            offs = [(0, 0), (1, 0), (0, 1), (1, 1)][:R]
            if y0 == 8:  # keep row 9 free
                offs = [(0, 0), (1, 0), (0, -1), (1, -1)][:R]
            for r, (dx, dy) in enumerate(offs):
                exp[(b, r)] = (x0 + dx, y0 + dy)
    else:  # R = 4: the nearest free cells of the bank's column pair (rows 0..8, no leaders), banks in row order
        lead_xy = {(i % 11, i // 11) for i in LEAD}
        used = set()
        for b in sorted(range(8), key=lambda b: (dram[b].x, dram[b].y)):
            x0, y0 = dram[b].x, dram[b].y
            cells = [(x, y) for x in (x0, x0 + 1) for y in range(9) if (x, y) not in lead_xy and (x, y) not in used]
            cells.sort(key=lambda c: (abs(c[0] - x0) + abs(c[1] - y0), c[1], c[0]))
            for r in range(R):
                exp[(b, r)] = cells[r]
                used.add(cells[r])
    assert len(set(exp.values())) == 8 * R
    assert all(y <= 8 and x in (0, 1, 6, 7) for x, y in exp.values()), exp
    router = {}
    for y in range(9):
        for x in range(2, 6):
            router[y * 4 + (x - 2)] = (x, y)
    ex = {lin(*v) for v in exp.values()}
    rt = {lin(*v) for v in router.values()}
    assert not (ex & rt) and not (ex & set(LEAD)) and MHUB not in ex | rt and RHUB not in ex | rt
    return exp, router


def _hc_blob_host(L, li, banks=None):
    """Per HC core j: wd column tiles (4 streams x 9) then wu row tiles (4 streams x 8), bank-packed (bfp8)."""
    pa = f"layers.{li}.mlp_hyper_connection."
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
    return pack_blobs(hb, banks if banks is not None else balanced_banks([x.shape[0] for x in hb]))


def dp_raw():
    """MOE_DP_RAW=1: the HC down partial runs on 4 column tiles of one stream (s = j // 16) without r, and the
    reducers apply r per stream (hc_mix.hpp hc_xnw / red_down_r): dp no longer waits for the r multicast."""
    return os.environ.get("MOE_DP_RAW", "0") == "1"


def _hc_blob_host_raw(L, li, banks=None):
    """dp_raw blob per HC core j: wd tiles of the 4 column tiles 4q..4q+3 of stream s (s = j // 16, q = j % 16),
    order [i * 9 + n], then the same wu row tiles as _hc_blob_host (the up/gate stage keeps column j of every stream).
    """
    pa = f"layers.{li}.mlp_hyper_connection."
    wdT = torch.zeros(8192, 288)
    wdT[:, :256] = L.raw(pa + "input_mix_weight_down.weight").float().T
    wdT[:, 256:260] = L.raw(pa + "block_inject_weight.weight").float().T
    td = tiles_of(wdT)  # [256, 9]
    tu = tiles_of(L.raw(pa + "input_mix_weight_up.weight").float().T.contiguous())  # [8, 256]
    hb = []
    for j in HC:
        s, q = j // 16, j % 16
        a = [td[s * 64 + 4 * q + i, n] for i in range(4) for n in range(9)]
        b = [tu[k, s_ * 64 + j] for s_ in range(4) for k in range(8)]
        hb.append(torch.stack(a + b))
    return pack_blobs(hb, banks if banks is not None else balanced_banks([x.shape[0] for x in hb]))


def hc_banks(md):
    """MOE_HC_NEAR=1: HC core j reads its blob (NCRISC, NOC1) from a bank near it (pack.near_banks); default 0: the
    balanced assignment (bank j % 8). Measured: no gain, see docs/MOE_LAYER.md."""
    if os.environ.get("MOE_HC_NEAR", "0") != "1":
        return None
    opt = md.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
    return near_banks([(core(j).x, core(j).y) for j in HC], [(c.x, c.y) for c in opt])


_HC_BLOB_MEMO = {}  # (mesh, key) -> (device blob, p0): shared by every MoeLayer of the process (decode buckets)


def hc_blob(L, li, md):
    fn = _hc_blob_host_raw if dp_raw() else _hc_blob_host
    PACK_CACHE = pack_dir(fn)  # cache dir keyed by the packing code (tt/fused/pack_key.py)
    banks = hc_banks(md)
    key = f"L{li}.moe_hc.hw" + ("" if banks is None else ".near1")
    pt, pm = os.path.join(PACK_CACHE, key + ".tensorbin"), os.path.join(PACK_CACHE, key + ".meta.pt")
    mk = (id(md), pt)
    if mk in _HC_BLOB_MEMO:
        return _HC_BLOB_MEMO[mk]
    if os.path.exists(pt) and os.path.exists(pm):
        host, p0 = ttnn.load_tensor(pt), torch.load(pm)
    else:
        os.makedirs(PACK_CACHE, exist_ok=True)
        w, p0 = fn(L, li, banks)
        host = ttnn.from_torch(
            w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
        )
        ttnn.dump_tensor(pt + ".tmp.tensorbin", host)
        os.replace(pt + ".tmp.tensorbin", pt)
        torch.save(p0, pm)
    _HC_BLOB_MEMO[mk] = (ttnn.to_device(host, md, memory_config=ttnn.DRAM_MEMORY_CONFIG), p0)
    return _HC_BLOB_MEMO[mk]


RT_ROUTES = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/acc_text_router_ids.pt"
_rt_routes = {}


def rt_map(li, R, B=32):
    """rt_static expert -> expert-core map of layer li, packed 2 bits per expert (16 words). MOE_RT_MAP=bal (default):
    balanced on measured popularity: acc_text fp32 routes (RT_ROUTES), w_e = P(e in the union of B random rows),
    largest first onto the least-loaded core (core 0 starts with the shared expert). The 32 positions
    tests/time_decoder.py ROUTES=text times (randperm seed 0) are left out. MOE_RT_MAP=mod, or no routes file: e % R."""
    m = [e % R for e in range(256)]
    if os.environ.get("MOE_RT_MAP", "bal") == "bal" and os.path.exists(RT_ROUTES):
        if not _rt_routes:
            _rt_routes.update(torch.load(RT_ROUTES, weights_only=False))
        ids = _rt_routes[li].long()
        keep = torch.ones(ids.shape[0], dtype=torch.bool)
        keep[torch.randperm(ids.shape[0], generator=torch.Generator().manual_seed(0))[:32]] = False
        p = torch.bincount(ids[keep].flatten(), minlength=256).float() / int(keep.sum())
        w = 1 - (1 - p) ** B
        load = [1.0] + [0.0] * (R - 1)
        for e in torch.argsort(w, descending=True, stable=True).tolist():
            c = min(range(R), key=lambda c: load[c])
            m[e] = c
            load[c] += float(w[e])
    words = [0] * 16
    for e in range(256):
        words[e >> 4] |= m[e] << (2 * (e & 15))
    return words


def layout(EXP, RT, EXPR, R, KB, NBLK):
    la = LayoutAlloc()
    for name, fmt, n, cores in (
        [
            # multicast / remote targets first (same offset on every core of the set). Order matters: a CB goes at the
            # max top over its cores, so role-private CBs of small roles come last (leaders are never expert cores).
            ("xm", "bf16", 64, XFR + [MHUB]),
            ("r", "bf16", 4, HCR + [MHUB] + (RED if dp_raw() else [])),
            ("h", "bf16", 8, HCR + [MHUB]),
            ("inj", "bf16", 4, HCR + [MHUB]),
            ("hcst", "bf16", 12, HCR + [MHUB] + RED),
            ("cst", "bf16", 33, EXPR + [RHUB]),
            ("W", "fp32", 9, EXPR + [RHUB]),
            ("rt", "bf16", 1, EXPR + [RHUB]),
            # HC mix + partial sum + combine
            ("pin", "fp32", R, HC),
            ("x", "fp32", 4, HC),
            ("xc", "fp32", 4, HC),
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
            ("yp", "bf16", 1, HC),
            ("rr", "bf16", 1, HC),
            ("hn", "fp32", 4, HC),
        ]
        + ([("xd", "fp32", 4, HC), ("nwd", "bf16", 4, HC), ("xt", "bf16", 4, HC)] if dp_raw() else [])
        + [
            # experts
            ("hx", "bf16", 16, EXP),
            ("gu", "bfp8", NBLK * 2 * KB, EXP),
            ("dn", "bfp8", 3 * 64, EXP),
            ("eh", "bf16", 2, EXP),
            ("acc", "fp32", 16, EXP),
            ("po", "fp32", 8, EXP),
            # routers
            ("lg", "fp32", 9, RT + [RHUB]),
            ("tk", "bf16", 8, RT + [RHUB]),
            ("rq", "fp32", 3, RT),
            ("wr", "bf16", 16, RT),
            ("rpo", "fp32", 1, RT),
            ("tks", "bf16", 1, RT),
            ("act", "bf16", 1, RT + [RHUB]),  # active mask page: NCRISC at +0, BRISC at +128
            ("tkr", "bf16", 1, RT),  # tk_merge: row candidates (8 x 64 B) at +0, the merged record at +1024
            # leaders, hubs
            ("ssr", "fp32", 8, LEAD + [MHUB]),
            ("ssl", "fp32", 1, LEAD),
            ("hs", "fp32", 16, [MHUB]),
            ("rdp", "fp32", 64, RED),
            ("rh", "bf16", 4, RED),
            ("rt1", "fp32", 1, RED),
            ("gg", "bf16", 64, [MHUB]),
            ("sel", "fp32", 1, [RHUB]),
            ("ws", "fp32", 1, [RHUB]),
            ("p", "fp32", 1, [RHUB]),
            ("s", "fp32", 1, [RHUB]),
            ("fid", "bf16", 1, [RHUB]),
            ("tok", "bf16", 1, [RHUB]),
            ("tok2", "bf16", 1, [RHUB]),
            ("ido", "bf16", 1, [RHUB]),
        ]
    ):
        if RES and name in ("wd", "wu"):
            continue
        la.add(name, fmt, n, cores)
    if RES:
        res_place(la, HC)
    return la


def build(md, t, B, p0, par, forced, R=3, KB=16, NBLK=8, DEPTH=1, res=(0, 0, 0), rmap=None, active=None):
    DEPTH = int(os.environ.get("MOE_GU_DEPTH", DEPTH))  # gate/up blocks in flight per expert core (A/B knob)
    exp, router = roles(md, R)
    EXP = sorted(lin(*v) for v in exp.values())
    RT = sorted(lin(*v) for v in router.values())
    EXPR = [lin(x, y) for x in (0, 1, 6, 7) for y in range(9)]
    la = layout(EXP, RT, EXPR, R, KB, NBLK)
    la.check_l1(md, [t["rb"].buffer_address()] + list(t["gsem_addr"]), "moe_layer")
    sems = dict(
        sem_ss=0,
        sem_dp=1,
        sem_r=2,
        sem_h=3,
        sem_xf=4,
        sem_go=5,
        sem_po=6,  # HC cores
        sem_xg=6,  # mix hub
        sem_rp=6,  # MoE hub
        sem_g=7,  # mix hub
        sem_tk=7,  # MoE hub
        sem_rq=7,  # router q = 0 cores
        sem_wr=8,  # mix hub
        sem_rl=8,  # expert-column rects (multicast)
        sem_rw=9,
        sem_cnt0=10,  # 10, 11
        sem_crd0=12,  # 12, 13
        sem_chain=14,  # expert cores: gate/up read chain token (gu_chain)
        sem_xw=15,  # HC cores: weight-read release from the mix hub (x_first; the hub counts x-ins on sem_wr)
    )
    n_sems = 16
    # dp_noc (dynamic NOC mode only): NOC of the HC down-partial sends, 0 own, 1 other (default), 2 by direction.
    # B=32: the 64 x 9 dp tiles into the row-9 reducers take 23 us on NOC0, 7 us on NOC1 (docs/HC_MIX.md)
    DP_NOC = int(os.environ.get("MOE_DP_NOC", "1"))
    TK_MERGE = os.environ.get("MOE_TK_MERGE", "1") == "1" and os.environ.get("MOE_TK_SPLIT", "1") == "1"
    assert DP_NOC == 0 or os.environ.get("MOE_DYN_NOC", "1") == "1"
    named = (
        la.named_args()
        + list(sems.items())
        + [("gu_kb", KB), ("gu_nblk", NBLK), ("gu_depth", DEPTH), ("dp_noc", DP_NOC)]
        # weight streams over both NOCs (dynamic NOC mode). gu_split n: every n-th gate/up block on the other NOC, so
        # both NOCs carry ~equal bytes with the down stream (one NOC caps a bank at ~42-49 GB/s, both ~63; bench_dram).
        # Measured (chip0 end): B=1 100.8 -> 96.5 us (n=3), B=32 690 -> 626 us (n=4). HC blob chunks alternate.
        + [
            (
                "gu_split",
                int(
                    os.environ.get(
                        "MOE_GU_SPLIT", ("3" if B <= 8 else "4") if os.environ.get("MOE_DYN_NOC", "1") == "1" else "0"
                    )
                ),
            ),
            ("hc_split", int(os.environ.get("MOE_HC_SPLIT", "1"))),
            ("gu_chain", int(os.environ.get("MOE_GU_CHAIN", "0"))),
            ("tk_split", int(os.environ.get("MOE_TK_SPLIT", "1"))),
            # rt_static: expert e on a fixed expert core (rt_map), in id order (batch-invariant rows). Default on for
            # B > 1 (release: API test_non_uniform_seeding needs same-seed rows to agree across batch neighbours; 22/22
            # with it, apitest1; accuracy vs fp32 not worse; ~+2 % of the B=32 step). The long evals ran with it off.
            ("rt_static", int(os.environ.get("MOE_RT_STATIC", "1" if B > 1 else "0") == "1")),
            ("x_first", int(os.environ.get("MOE_X_FIRST", "0"))),
            ("res", int(RES)),
            # resident blob refill point: 0 after this program's HC mix, 1 after the expert partials are in
            ("res_at", int(os.environ.get("MOE_RES_AT", "0"))),
            ("dp_raw", int(dp_raw())),
            # tk_merge: row b's top-8 merge on router b, the hub only collects (needs the distributed top-k rows)
            ("tk_merge", int(TK_MERGE)),
            # xm_direct / h_direct: HC cores multicast mixed x, reducers multicast h, without the mix-hub hop
            ("xm_direct", int(os.environ.get("MOE_XM_DIRECT", "0"))),
            ("h_direct", int(os.environ.get("MOE_H_DIRECT", "0"))),
            ("sem_tkr", 10),  # router cores (never expert cores, where id 10 is sem_cnt0)
        ]
        # dp_raw CBs only exist with MOE_DP_RAW=1; the kernel names them in every build
        + ([] if dp_raw() else [("cb_xd", 0), ("cb_nwd", 0), ("cb_xt", 0)])
    )
    allc = list(range(110))
    cores = crs([core(i) for i in allc])
    pall = [md.worker_core_from_logical_core(core(i)) for i in allc]

    def noc(i):
        return pall[i]

    def ncores_in(p0_, p1_):
        return sum(p0_.x <= p.x <= p1_.x and p0_.y <= p.y <= p1_.y for p in pall)

    def rect5(a, b):
        pa, pb = noc(a), noc(b)
        return [pa.x, pa.y, pb.x, pb.y, ncores_in(pa, pb)]

    rects = rect5(lin(0, 0), lin(1, 8)) + rect5(lin(6, 0), lin(7, 8))
    assert rects[4] == 18 and rects[9] == 18
    hcr = rect5(0, 65)
    xfr = rect5(0, 98)
    assert hcr[4] == 66 and xfr[4] == 99
    common = [
        t["hin"],
        t["cst"],
        t["hnw"],
        t["hw"],
        t["Wr"],
        t["Wsgu"],
        t["Wsd"],
        t["Wegu"],
        t["Wed"],
        t["fid"],
        t["hout"],
        t["dbgx"],
        t["dbgo"],
        t["ids"],
        t["lg"],
        t["ts"],
    ]
    common = [x.buffer_address() for x in common]
    common += [B, int(forced), R, t["rb"].buffer_address() + 2048 * par, t["gsem_addr"][par]]
    assert len(common) == 21
    common += hcr + xfr + [noc(MHUB).x, noc(MHUB).y, noc(RHUB).x, noc(RHUB).y] + rects
    assert len(common) == 45
    common += rect5(0, 109)
    for j in range(64):
        common += [noc(j).x, noc(j).y]
    assert len(common) == 50 + 128
    for i in RED:
        common += [noc(i).x, noc(i).y]
    assert len(common) == 196
    common += list(res)  # A_RES: own tag, successor tag, successor blob address (gdn_layer.res_args)
    assert len(common) == 199
    common += list(rmap) if rmap is not None else [0] * 16  # A_RMAP (rt_static)
    assert len(common) == 215
    common += [active.buffer_address() if active is not None else 0]  # A_ACT
    for ri in range(32):  # A_RTXY: router ridx -> NOC x, y (tk_merge: the merger of row ridx)
        q = noc(lin(*router[ri]))
        common += [q.x, q.y]
    inv_exp = {lin(*v): k for k, v in exp.items()}
    inv_rt = {lin(*v): k for k, v in router.items()}
    rt_args, tr_args = [], []
    for i in allc:
        lead = noc((i // 8) * 8 + 2) if i < 64 else noc(0)
        b_, r_ = inv_exp.get(i, (0, 0))
        ridx = inv_rt.get(i, 0)
        peers = []
        for p in range(8):
            q = noc(lin(*exp[(p, r_)])) if i in inv_exp else noc(0)
            peers += [q.x, q.y]
        if i in inv_rt:  # router: peer[0] = the q = 0 core of the same N tile
            q = noc(lin(2, ridx // 4))
            peers[0:2] = [q.x, q.y]
        hct = []
        for m in range(8):
            q = noc(b_ + 8 * m)
            hct += [q.x, q.y]
        a = [i, lead.x, lead.y, p0[i] if i in HC else 0, ridx, b_, r_] + peers + hct
        assert len(a) == NPA
        if i in inv_exp:  # gu_chain successor: the next core (r + 1) % R of the same bank
            q = noc(lin(*exp[(b_, (r_ + 1) % R)]))
            a += [q.x, q.y]
        elif i in inv_rt and ridx % 4 == 0:  # tk_split: routers q = 1..3 of this logit tile
            for q_ in range(1, 4):
                q = noc(lin(*router[ridx + q_]))
                a += [q.x, q.y]
        rt_args.append((core(i), a))
        tr_args.append((core(i), [ridx, r_, i]))
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for n_ in ("rq", "lg", "sel", "acc", "pin", "xc"):
        modes[la.ids[n_]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    role_d = [
        UnifiedCompileTimeCoreDescriptor("is_hc", crs([core(i) for i in HC]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_leader", crs([core(i) for i in LEAD]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_mhub", crs([core(MHUB)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_router", crs([core(i) for i in RT]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hub", crs([core(RHUB)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_exp", crs([core(i) for i in EXP]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_red", crs([core(i) for i in RED]), 1, 0),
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
            trisc_common_runtime_args=[f32_bits(EPS), R, B],
            trisc_compute_config=cfg,
            unified_compile_time_core_descriptors=role_d,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rt_args, brisc_args=rt_args, trisc_args=tr_args
            ),
            noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
            if os.environ.get("MOE_DYN_NOC", "1") == "1"
            else ttnn.NOC_MODE.DM_DEDICATED_NOC,
        )
        kr = ukd.get_kernel_descriptors()
        # the mix hub uses ids 0, 1, 5..8 only: the others stay free there for the 2 fabric connections (2 each)
        nomhub = crs([core(i) for i in allc if i != MHUB])
        sem_d = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=cores if i in (0, 1, 5, 6, 7, 8) else nomhub, initial_value=0)
            for i in range(n_sems)
        ]
        prog = ttnn.ProgramDescriptor(kernels=kr.kernels, cbs=la.descs, semaphores=sem_d)
        g = kr.get_group_by_arg("is_mhub", 1)
        src, dst = md.get_fabric_node_id(coord), md.get_fabric_node_id(other)
        hc_ = core(MHUB)
        for kidx, link in ((g.ncrisc_kernel_index, 0), (g.brisc_kernel_index, 1)):
            args = prog.kernels[kidx].runtime_args[hc_.x][hc_.y]
            assert len(args) == NPA
            args.extend([int(dst.mesh_id), int(dst.chip_id)])
            args.extend(ttnn.setup_fabric_connection(md, src, dst, link, prog, hc_))
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return mpd, la, dict(exp=exp, router=router, EXP=EXP, RT=RT)


def u32_ids(v, md):
    x = ttnn.from_torch(
        v.to(torch.int32).reshape(1, 256),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class MoeLayer:
    """MoE half of layer li. hin/hout: [32, 8192] fp32 TILE per chip (sharded [64, 8192]).
    forced_ids: optional [B, 8] int expert ids replacing the device top-8 (debug).
    active: optional active-slot mask (tt.fused.common.active_tensor). Slots with 0 route nothing (no router top-k,
    no experts in the union, so no expert work for them); their hout rows are don't-care. None: all slots active.
    Set self.active and call rebuild() to change it after construction."""

    def __init__(self, shared, L, li, B, hin, hout, forced_ids=None, R=3, KB=16, NBLK=8, DEPTH=1, active=None):
        from tt.weights import load_hc, load_moe

        R = int(os.environ.get("MOE_R", R))  # expert cores per DRAM bank
        md = shared.md
        self.md = md
        hcw = load_hc(L, f"layers.{li}.mlp_hyper_connection.", f"L{li}.mlp_hc")
        mw = load_moe(L, li)
        hw, p0 = hc_blob(L, li, md)
        fid = torch.zeros(256, dtype=torch.int32)
        if forced_ids is not None:
            fid[: forced_ids.numel()] = forced_ids.flatten().to(torch.int32)
        t = dict(
            hin=hin,
            cst=shared.cst,
            hnw=hcw.nw,
            hw=hw,
            Wr=mw["Wr"],
            Wsgu=mw["Wsgu"],
            Wsd=mw["Wsd"],
            Wegu=mw["Wegu"],
            Wed=mw["Wed"],
            fid=u32_ids(fid, md),
            hout=hout,
            dbgx=shared.dbgx,
            dbgo=shared.dbgo,
            ids=u32_ids(torch.zeros(256, dtype=torch.int32), md),
            lg=dev(torch.zeros(32, 288), md, ttnn.float32),
            ts=shared.ts,
            rb=shared.rb,
            gsem_addr=shared.gsem_addr,
        )
        self.t = t
        self.res_tag, self.res_blob, self.res_p0 = res_new_tag(), hw, [p0[j] for j in HC]
        self._bargs = (md, t, B, p0)
        self._bkw = (forced_ids is not None, R, KB, NBLK, DEPTH)
        self.rmap = rt_map(li, R)
        self.active = active
        self.rebuild()
        self.io = [
            t[k]
            for k in (
                "hin",
                "cst",
                "hnw",
                "hw",
                "Wr",
                "Wsgu",
                "Wsd",
                "Wegu",
                "Wed",
                "fid",
                "hout",
                "dbgx",
                "dbgo",
                "ids",
                "lg",
                "ts",
                "rb",
            )
        ]

    def rebuild(self):
        self.progs = [
            build(*self._bargs, par, *self._bkw, res=res_args(self), rmap=self.rmap, active=self.active)
            for par in range(2)
        ]
        self.la, self.roles = self.progs[0][1], self.progs[0][2]

    def run(self, par=1):
        ttnn.generic_op(self.io + ([self.active] if self.active is not None else []), self.progs[par][0])
