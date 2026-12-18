# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused decode tail: final HC mixer -> LM head -> top-32 -> 2-chip exchange -> sampler.

MODE=acc   : real final hyper states (goldens short.pt), debug logits + debug top-32; logits PCC, top-32 sets, greedy
             token vs fp32 argmax, sampler bit-exactness vs a host model, same token on both chips, large seeds.
MODE=dist  : one logits row in every user row, distinct seeds, many launches: chi-square of the sampled tokens
             against softmax of the top-k / top-p filtered device candidates (T = 1.0 and 0.6).
MODE=perf  : timing (no debug outputs) with per-core timestamps.
Env: B (1..32), R (readers per DRAM bank), W (columns per block), NBUF, RNOC, NREP.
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
from tt.fused.common import (  # noqa: E402
    GRID_X,
    GRID_Y,
    CBAlloc,
    const_tiles,
    crs,
    f32_bits,
    tile_row_tensor,
    ts_read,
    ts_tensor,
)
from tt.weights import BFP8, TP, WeightLoader, load_hc  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/test_lmhead.cpp"
GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/short.pt"
VOCAB = 248320
VL = VOCAB // TP  # 124160 per chip
NT = VL // 32  # 3880 column tiles per chip
TICK_HZ = 1.35e9
HUB = (10, 9)
P_FAB = 23

# ----------------------------------------------------------------------------------------------- host sampler model
EXP2_TBL = [round(2**30 * 2 ** (-j / 64)) for j in range(64)]
M64 = (1 << 64) - 1


def f2key(b):
    b &= 0xFFFFFFFF
    k = b ^ (0x7FFFFFFF if b >> 31 else 0)
    return k - (1 << 32) if k >> 31 else k


def f2fix(b):
    e = (b >> 23) & 0xFF
    if e == 0:
        return 0
    m = (b & 0x7FFFFF) | 0x800000
    sh = e - 130
    v = m << min(sh, 39) if sh >= 0 else (0 if sh <= -32 else m >> (-sh))
    return -v if b >> 31 else v


def exp_neg_q24(y):
    if y >= (32 << 20):
        return 0
    z = (y * 1512775) >> 20
    n = z >> 20
    if n >= 25:
        return 0
    f = z & 0xFFFFF
    j, rr = f >> 14, f & 0x3FFF
    a = (rr * 744261118) >> 20
    poly = (1 << 30) - a + ((a * a) >> 31)
    w30 = (EXP2_TBL[j] * poly) >> 30
    return w30 >> (6 + n)


def rng_u32(seed_lo, seed_hi, counter):
    z = (((seed_hi << 32) | seed_lo) + (counter + 1) * 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    z ^= z >> 31
    return z >> 32


def host_sample(bits, par):
    """bits: 32 fp32 bit patterns (sorted best first); par: 16 ints. -> index (bit-exact model of lm::sample)."""
    if par[0] & 1:
        return 0
    topk = par[1] if 0 < par[1] <= 32 else 32
    l0 = f2fix(bits[0])
    w = [exp_neg_q24(((l0 - f2fix(b)) * par[2]) >> 16) for b in bits[:topk]]
    n, S = len(w), sum(w)
    p30 = par[3] & 0xFFFFFFFF
    if p30 < (1 << 30):
        cum, m = 0, 0
        while m < n and (cum << 30) < p30 * S:
            cum += w[m]
            m += 1
        n = max(m, 1)
    mp = par[4] & 0xFFFFFFFF
    if mp:
        m = 1
        while m < n and w[m] >= mp:
            m += 1
        n = m
    Sm = sum(w[:n])
    u = rng_u32(par[5] & 0xFFFFFFFF, par[6] & 0xFFFFFFFF, par[7] & 0xFFFFFFFF)
    t = (u * Sm) >> 32
    cum = 0
    for i in range(n):
        cum += w[i]
        if cum > t:
            return i
    return n - 1


def make_params(B, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0, seeds=None, counter=0):
    """[32, 16] int32 params rows (see lmhead.hpp Param). Unseeded rows get a fresh random 64-bit seed."""
    p = np.zeros((32, 16), dtype=np.int64)
    rs = np.random.default_rng()
    for r in range(32):
        s = seeds[r] if seeds is not None and seeds[r] is not None else int(rs.integers(0, 2**63))
        greedy = temperature == 0
        p[r, 0] = 1 if greedy else 0
        p[r, 1] = top_k if 0 < top_k <= 32 else 32
        p[r, 2] = 0 if greedy else min(round(65536 / temperature), 1 << 24)
        p[r, 3] = min(round(top_p * 2**30), 2**30)
        p[r, 4] = round(min_p * 2**24)
        p[r, 5] = s & 0xFFFFFFFF
        p[r, 6] = (s >> 32) & 0xFFFFFFFF
        p[r, 7] = counter
    return p


def to_i32(p):
    return torch.from_numpy(((p + 2**31) % 2**32 - 2**31).astype(np.int32))


# ----------------------------------------------------------------------------------------------- placement
def bank_readers(md, R, noc):
    """R logical reader cores per DRAM bank, on the row of the bank's optimal worker (nearest first; a row shared by
    two banks split at the right bank's column), then the rest of the row, the row above, the row below."""
    best = None
    for c in range(md.get_num_devices()):
        a = md.get_optimal_dram_bank_to_logical_worker_assignment(noc, ttnn.MeshCoordinate(0, c))
        ws = [a[b] for b in sorted(a)] if isinstance(a, dict) else list(a)
        east = sum(w.x for w in ws)
        if best is None or east > best[0]:
            best = (east, ws)
    opt = best[1]
    used = {HUB}
    out = {b: [] for b in range(len(opt))}
    cand = {}
    for b, w in enumerate(opt):
        mates = sorted(c.x for c in opt if c.y == w.y)
        k, n = mates.index(w.x), len(mates)
        lo = w.x if k else 0
        hi = mates[k + 1] if k + 1 < n else GRID_X
        cand[b] = [(w.y, range(lo, hi)), (w.y, range(GRID_X)), (w.y - 1, range(GRID_X)), (w.y + 1, range(GRID_X))]
    for ph in range(4):
        for b, w in enumerate(opt):
            y, xs = cand[b][ph]
            if not 0 <= y < GRID_Y:
                continue
            for x in sorted(xs, key=lambda x: (abs(x - w.x), x)):
                if len(out[b]) < R and (x, y) not in used:
                    used.add((x, y))
                    out[b].append((x, y))
    for b in out:  # fallback: nearest free cores anywhere
        w = opt[b]
        free = sorted(
            [(x, y) for y in range(GRID_Y) for x in range(GRID_X) if (x, y) not in used],
            key=lambda c: (abs(c[1] - w.y), abs(c[0] - w.x)),
        )
        while len(out[b]) < R:
            c = free.pop(0)
            used.add(c)
            out[b].append(c)
    return out


def bank_rows(md, R, noc):
    """Each DRAM bank gets its own worker row (its optimal worker's row; of two banks sharing a row the right one moves
    to a free neighbouring row), R readers nearest the optimal worker's column."""
    best = None
    for c in range(md.get_num_devices()):
        a = md.get_optimal_dram_bank_to_logical_worker_assignment(noc, ttnn.MeshCoordinate(0, c))
        ws = [a[b] for b in sorted(a)] if isinstance(a, dict) else list(a)
        east = sum(w.x for w in ws)
        if best is None or east > best[0]:
            best = (east, ws)
    opt = best[1]
    rows = {}
    taken = set()
    for b in sorted(range(len(opt)), key=lambda b: opt[b].x, reverse=os.environ.get("ROWSWAP") == "1"):
        y = opt[b].y
        if y in taken:
            for dy in (-1, 1, -2, 2):
                if 0 <= y + dy < GRID_Y and y + dy not in taken and y + dy not in {w.y for w in opt}:
                    y = y + dy
                    break
        assert y not in taken
        taken.add(y)
        rows[b] = y
    for kv in filter(None, os.environ.get("BANKROWS", "").split(",")):  # e.g. "0:2,4:5"
        b, y = (int(v) for v in kv.split(":"))
        rows[b] = y
    assert len(set(rows.values())) == len(rows)
    rb = {b: R for b in range(len(opt))}
    for kv in filter(None, os.environ.get("RB", "").split(",")):  # readers per bank override, e.g. "0:10"
        b, n = (int(v) for v in kv.split(":"))
        rb[b] = n
    out = {}
    for b, w in enumerate(opt):
        xs = [x for x in range(GRID_X) if (x, rows[b]) != HUB]
        xs.sort(key=lambda x: (abs(x - w.x), x))
        assert len(xs) >= rb[b]
        out[b] = [(x, rows[b]) for x in xs[: rb[b]]]
    return out


class Plan:
    def __init__(self, md, R, W, NBUF, rnoc):
        self.R, self.W, self.NBUF, self.rnoc = R, W, NBUF, rnoc
        self.dfl = int(os.environ.get("DFL", "4"))
        self.gate = int(os.environ.get("GATE", "1"))
        if not os.environ.get("BANKROWS"):
            os.environ["BANKROWS"] = "0:2,4:5"
        self.kc = int(os.environ.get("KC", "8"))
        nbank = md.dram_grid_size().x
        assert NT % nbank == 0
        self.nbank, self.cpb = nbank, NT // nbank
        place = bank_rows if os.environ.get("PLACE", "rows") == "rows" else bank_readers
        readers = place(md, R, ttnn.NOC.NOC_0 if rnoc == 0 else ttnn.NOC.NOC_1)
        self.lm = []  # (x, y, bank, c0, ncol)
        for b in range(nbank):
            rb = len(readers[b])
            for i, (x, y) in enumerate(readers[b]):
                c0 = self.cpb * i // rb
                c1 = self.cpb * (i + 1) // rb
                self.lm.append((x, y, b, c0, c1 - c0))
        lm_set = {(x, y) for x, y, *_ in self.lm}
        allc = [(x, y) for y in range(GRID_Y) for x in range(GRID_X)]
        spare = [c for c in allc if c not in lm_set and c != HUB]
        assert len(spare) >= 9, f"R={R}: need 9 non-LM cores (xc + 8 leaders), have {len(spare)}"
        self.xc = spare.pop()
        self.leaders = spare[:8]
        rest = spare[8:] + sorted(lm_set, key=lambda c: (c[1], c[0]))
        self.hc = []
        for g in range(8):
            self.hc.append(self.leaders[g])
            self.hc += rest[7 * g : 7 * g + 7]
        assert len(self.hc) == 64 and len(set(self.hc)) == 64
        self.L = len(self.lm)
        self.mergers = [self.lm[(r * self.L) // 32][:2] for r in range(32)]


def cc(c):
    return ttnn.CoreCoord(c[0], c[1])


def build(md, plan, B, ts, tens, dbg_logits, gsems, nlink_sel=0):
    """-> [MeshProgramDescriptor for parity 0, 1]."""
    allc = [(x, y) for y in range(GRID_Y) for x in range(GRID_X)]
    all_crs = crs([cc(c) for c in allc])
    hc_set = [cc(c) for c in plan.hc]
    mix_set = crs(hc_set + [cc(HUB)])
    lm_crs = crs([cc((x, y)) for x, y, *_ in plan.lm])
    lead_hub = crs([cc(c) for c in plan.leaders] + [cc(HUB)])
    cb = CBAlloc(all_crs)
    nmrg = -(-plan.L * 256 // 2048)
    # 1. shared (remote-write targets, same address on every core)
    for name, fmt, n in [
        ("hs", "bf16", 64),
        ("mrg", "bf16", nmrg),
        ("xg", "bf16", 4),
        ("xr", "bf16", 8),
        ("tok", "bf16", 1),
        ("meta", "bf16", 1),
        ("ts", "bf16", 2),
        ("r", "bf16", 4),
        ("h", "bf16", 8),
        ("ssr", "fp32", 8),
    ]:
        cb.add(name, fmt, n)
    shared = cb.total
    # 2. mixer
    hc_crs = crs(hc_set)
    mix_hc = 0
    for name, fmt, n, cores in [
        ("cst", "bf16", 12, mix_set),
        ("x", "bf16", 4, hc_crs),
        ("nw", "bf16", 4, hc_crs),
        ("wd", "bfp8", 36, hc_crs),
        ("wu", "bfp8", 32, hc_crs),
        ("sq", "fp32", 4, hc_crs),
        ("ss", "fp32", 1, hc_crs),
        ("xn", "bf16", 4, hc_crs),
        ("dp", "fp32", 9, hc_crs),
        ("g", "bf16", 4, hc_crs),
        ("bin", "bf16", 1, hc_crs),
        ("tmp", "bf16", 4, hc_crs),
        ("ssl", "fp32", 1, crs([cc(c) for c in plan.leaders])),
        ("dl", "fp32", 9, crs([cc(c) for c in plan.leaders])),
        ("hsc", "fp32", 2, crs([cc(HUB)])),
        ("inj", "bf16", 4, crs([cc(HUB)])),
    ]:
        cb.add(name, fmt, n, cores)
        if cores is hc_crs or cores is mix_set:
            mix_hc += {"bf16": 2048, "fp32": 4096, "bfp8": 1088}[fmt] * n
    # 3. LM
    cb.add("w", "bfp8", plan.NBUF * 64 * plan.W, lm_crs)
    cb.add("lg", "fp32", 16, lm_crs)
    cb.add("cand", "bf16", 4, lm_crs)
    cb.add("scr", "bf16", 1, lm_crs)
    lm_own = plan.NBUF * 64 * plan.W * 1088 + 16 * 4096 + 5 * 2048
    # 4. leaders + hub
    cb.add("dpr", "fp32", 72, lead_hub)
    print(
        f"L1 (CBs) per LM core: shared {shared/1024:.0f} KB + mixer {mix_hc/1024:.0f} KB (addr hole on every LM core)"
        f" + LM {lm_own/1024:.0f} KB = {(shared+mix_hc+lm_own)/1024:.0f} KB"
    )
    sems = [
        "sem_ss",
        "sem_dp",
        "sem_r",
        "sem_h",
        "sem_hs",
        "sem_hs2",
        "sem_mrg",
        "sem_xg",
        "sem_xr",
        "sem_tok",
        "sem_ld",
        "sem_go",
    ]
    named = (
        cb.named_args()
        + [(s, i) for i, s in enumerate(sems)]
        + [
            ("wblk", plan.W),
            ("nbuf", plan.NBUF),
            ("nbank", plan.nbank),
            ("cpb", plan.cpb),
            ("rnoc", plan.rnoc),
            ("dbg_logits", int(dbg_logits)),
            ("gate", plan.gate),
            ("kc", plan.kc),
            ("dfl", plan.dfl),
        ]
    )
    noc = lambda c: md.worker_core_from_logical_core(cc(c))  # noqa: E731
    hub_n, xc_n = noc(HUB), noc(plan.xc)
    a0, a1 = noc((0, 0)), noc((10, 8))
    b0, b1 = noc((0, 9)), noc((9, 9))
    t_x, t_cst, hcw, t_lm, t_par, t_out, t_dbg, t_lg = tens
    mtab = []
    for c in plan.mergers:
        n = noc(c)
        mtab += [n.x, n.y]
    # per-core args
    cidx = {c: i for i, c in enumerate(allc)}
    pc = {c: [cidx[c], 0, 0, 0, 0, 0, 0, 0, 0xFFFFFFFF] + [0] * 14 for c in allc}
    tr = {c: [0] for c in allc}
    for j, c in enumerate(plan.hc):
        ln = noc(plan.hc[(j // 8) * 8])
        pc[c][1:4] = [j, ln.x, ln.y]
    for g, c in enumerate(plan.leaders):
        snd = []
        for i in range(1, 8):
            n = noc(plan.hc[8 * g + i])
            snd += [n.x, n.y]
        pc[c][9:23] = snd
    for li, (x, y, bank, c0, ncol) in enumerate(plan.lm):
        rnb = dict(tuple(int(v) for v in kv.split(":")) for kv in filter(None, os.environ.get("RNB", "0:1").split(",")))
        pc[(x, y)][4:10] = [bank, c0, ncol, li, 0xFFFFFFFF, rnb.get(bank, plan.rnoc)]
        tr[(x, y)] = [ncol]
    for r, c in enumerate(plan.mergers):
        pc[c][8] = r
    roles = [
        UnifiedCompileTimeCoreDescriptor("is_lm", lm_crs, 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hc", hc_crs, 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_leader", crs([cc(c) for c in plan.leaders]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hub", crs([cc(HUB)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_xc", crs([cc(plan.xc)]), 1, 0),
    ]
    mpds = []
    for par in range(2):
        mpd = ttnn.MeshProgramDescriptor()
        for col in range(md.get_num_devices()):
            common = [
                t_x.buffer_address(),
                t_cst.buffer_address(),
                hcw.nw.buffer_address(),
                hcw.Wd.buffer_address(),
                hcw.Wu.buffer_address(),
                t_lm.buffer_address(),
                t_par.buffer_address(),
                t_out.buffer_address(),
                t_dbg.buffer_address(),
                t_lg.buffer_address(),
                ts.buffer_address(),
                B,
                col * VL,
                hub_n.x,
                hub_n.y,
                xc_n.x,
                xc_n.y,
                a0.x,
                a0.y,
                a1.x,
                a1.y,
                99,
                b0.x,
                b0.y,
                b1.x,
                b1.y,
                10,
                plan.L,
                ttnn.get_global_semaphore_address(gsems[par]),
                par * 8192,
                1 if dbg_logits else int(os.environ.get("DBG_TOPK", "1")),
            ] + mtab
            assert len(common) == 31 + 64
            rt = [(cc(c), list(pc[c])) for c in allc]
            ukd = UnifiedKernelDescriptor(
                kernel_source=KSRC,
                core_ranges=all_crs,
                ncrisc_named_compile_time_args=named,
                brisc_named_compile_time_args=named,
                trisc_named_compile_time_args=named,
                ncrisc_common_runtime_args=common,
                brisc_common_runtime_args=common,
                trisc_common_runtime_args=[f32_bits(1e-6)],
                trisc_compute_config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("FID", "HiFi4")),
                    fp32_dest_acc_en=True,
                    math_approx_mode=False,
                ),
                unified_compile_time_core_descriptors=roles,
                per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                    ncrisc_args=rt, brisc_args=rt, trisc_args=[(cc(c), tr[c]) for c in allc]
                ),
                noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
            )
            kr = ukd.get_kernel_descriptors()
            sem_d = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(len(sems))]
            prog = ttnn.ProgramDescriptor(kernels=kr.kernels, cbs=cb.descs, semaphores=sem_d)
            coord = ttnn.MeshCoordinate(0, col)
            other = ttnn.MeshCoordinate(0, 1 - col)
            g = kr.get_group_by_arg("is_xc", 1)
            xcc = cc(plan.xc)
            args = prog.kernels[g.ncrisc_kernel_index].runtime_args[xcc.x][xcc.y]
            assert len(args) == P_FAB
            src, dst = md.get_fabric_node_id(coord), md.get_fabric_node_id(other)
            args.extend([int(dst.mesh_id), int(dst.chip_id)])
            args.extend(ttnn.setup_fabric_connection(md, src, dst, nlink_sel, prog, xcc))
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        mpds.append(mpd)
    return mpds


# ----------------------------------------------------------------------------------------------- golden
def golden_logits(L, h):
    """fp32 reference on the bf16-rounded input: hc_mix (no inject) + lm_head."""
    p = "hyper_connection_mixer."
    nw = L.raw(p + "hc_norm.weight").float()
    wd = L.raw(p + "input_mix_weight_down.weight").float()
    wu = L.raw(p + "input_mix_weight_up.weight").float()
    T = h.shape[0]
    xs = h.view(T, 4, 2048)
    xn = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(T, 8192) * (1 + nw)
    g = torch.sigmoid(torch.nn.functional.silu(xn @ wd.T / 4) @ wu.T).view(T, 4, 2048)
    hs = (g * xn.view(T, 4, 2048)).mean(1)
    lm = L.raw("lm_head.weight")
    out = torch.empty(T, VOCAB)
    for c0 in range(0, VOCAB, 16384):
        out[:, c0 : c0 + 16384] = hs @ lm[c0 : c0 + 16384].float().T
    return out, hs


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


# ----------------------------------------------------------------------------------------------- main
def main():
    mode = os.environ.get("MODE", "acc")
    B = int(os.environ.get("B", "32"))
    R = int(os.environ.get("R", "8"))
    W = int(os.environ.get("W", "4"))
    NBUF = int(os.environ.get("NBUF", "2"))
    rnoc = int(os.environ.get("RNOC", "0"))
    nrep = int(os.environ.get("NREP", "20"))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    fails = []
    try:
        plan = Plan(md, R, W, NBUF, rnoc)
        print(f"plan: R={R} ({plan.L} LM cores) W={W} NBUF={NBUF} RNOC={rnoc} xc={plan.xc} leaders={plan.leaders}")
        print("LM cores (x, y, bank, c0, ncol):", plan.lm)
        Lw = WeightLoader(md)
        t0 = time.time()
        hcw = load_hc(Lw, "hyper_connection_mixer.", "final_hc", with_inject=False)

        def b_lm(ch):
            return Lw.raw("lm_head.weight")[ch * VL : (ch + 1) * VL].float().T.contiguous()

        t_lm = Lw.put("lm_head", lambda: torch.cat([b_lm(c) for c in range(TP)], 0), BFP8, True)
        print(f"weights loaded in {time.time()-t0:.1f}s; lm_head {t_lm.shape} {t_lm.dtype}")

        gold = torch.load(GOLD, map_location="cpu", weights_only=False, mmap=True)
        fh = gold["dump"]["final_hyper"]
        if mode == "dist":
            # row 9 of short.pt: broad next-token distribution (18 / 16 tokens survive top_k 20 + top_p 0.95 at T 1.0 / 0.6)
            rows = [int(os.environ.get("DIST_ROW", "9"))] * 32
        else:
            rows = list(range(fh.shape[0] - 32, fh.shape[0]))
        h = torch.zeros(32, 8192)
        h[:B] = fh[rows[:B]].float()
        h = h.bfloat16().float()

        t_x = tile_row_tensor(h, "bf16", md)
        t_cst = tile_row_tensor(const_tiles(), "bf16", md)
        rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def rm_i32(t):
            x = ttnn.from_torch(t, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(md), **rm)
            return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        t_par = rm_i32(torch.zeros(32, 16, dtype=torch.int32))
        t_out = rm_i32(torch.zeros(1, 32, dtype=torch.int32))
        t_dbg = rm_i32(torch.zeros(32, 64, dtype=torch.int32))
        dbg_logits = mode == "acc"
        t_lg = tile_row_tensor(torch.zeros(32, VL if dbg_logits else 32), "fp32", md)
        ts = ts_tensor(md)
        gsems = [ttnn.create_global_semaphore(md, crs([cc(plan.xc)]), 0) for _ in range(2)]
        tens = (t_x, t_cst, hcw, t_lm, t_par, t_out, t_dbg, t_lg)
        mpds = build(md, plan, B, ts, tens, dbg_logits, gsems)
        io = [t_x, t_cst, hcw.nw, hcw.Wd, hcw.Wu, t_lm, t_par, t_out, t_dbg, t_lg, ts]
        launch = [0]

        def run(par_np=None):
            if par_np is not None:
                host = ttnn.from_torch(
                    to_i32(par_np),
                    dtype=ttnn.int32,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(md),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                ttnn.copy_host_to_device_tensor(host, t_par)
            ttnn.generic_op(io, mpds[launch[0] % 2])
            launch[0] += 1

        def read_i32(t):
            x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0))
            return x.view(2, -1, x.shape[-1]).to(torch.int64).numpy()

        def read_par():
            return read_i32(t_par)

        if mode == "api":  # tt.fused.lmhead.LmHead with GdnShared, sharded [64, 8192] hin as the layers write it
            from tt.fused.gdn_layer import GdnShared
            from tt.fused.lmhead import LmHead, params_tensor, tokens_tensor, write_params

            shared = GdnShared(md)
            hin = ttnn.to_device(
                ttnn.from_torch(
                    torch.cat([h, h]).bfloat16(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
                ),
                md,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            t_p, t_o = params_tensor(md), tokens_tensor(md)
            head = LmHead(shared, Lw, B, hin, t_p, t_o, dbg_topk=True)
            gl, _ = golden_logits(Lw, h[:B])
            ref = gl.argmax(-1)
            top2 = gl.topk(2, dim=-1).values
            for step in range(3):
                if step == 1:
                    write_params(t_p, make_params(B, temperature=0.6, seeds=list(range(32))), md)
                head.run()
                tok = read_i32(t_o)[:, 0, :B]
                same = (tok[0] == tok[1]).all()
                if step == 0:
                    bad = [r for r in range(B) if tok[0, r] != ref[r] and top2[r, 0] - top2[r, 1] > 0.05]
                    print(f"api greedy: chips equal {same}; mismatches beyond near-tie: {bad}")
                    if bad:
                        fails.append(f"api greedy {bad}")
                else:
                    cnt = read_i32(t_p)[:, :B, 7]
                    print(
                        f"api sample step {step}: chips equal {same}; counters {cnt[0, :4].tolist()}; tok {tok[0, :8]}"
                    )
                if not same:
                    fails.append(f"api step {step}: chips differ")
            for alt in (0, 1):
                ttnn.synchronize_device(md)
                t0 = time.time()
                for i in range(nrep):
                    head.run(i % 2 if alt else 0)
                ttnn.synchronize_device(md)
                print(
                    f"api: {nrep} launches, parity {'alternating' if alt else 0}, avg wall {(time.time()-t0)/nrep*1e6:.0f} us"
                )
            report_ts(ts_read(shared.ts, md), head.plan, B)
            return
        elif mode == "acc":
            t0 = time.time()
            gl, hs = golden_logits(Lw, h[:B])
            print(f"golden {time.time()-t0:.1f}s")
            gtop_v, gtop_i = gl.topk(32, dim=-1)
            # ---- greedy + debug logits
            run(make_params(B, temperature=0.0))
            ttnn.synchronize_device(md)
            lg = ttnn.to_torch(t_lg, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()
            dev = torch.cat([lg[:32], lg[32:]], dim=1)[:B]  # chip 0 vocab first half
            p = pcc(dev, gl)
            err = (dev - gl).abs()
            print(f"logits PCC {p:.6f}  maxabs {err.max():.4f}  mean abs {err.mean():.5f}  (golden std {gl.std():.3f})")
            if p < 0.999:
                fails.append(f"logits pcc {p}")
            for c in range(2):
                pc_ = pcc(lg[32 * c : 32 * c + B], gl[:, c * VL : (c + 1) * VL])
                print(f"  chip{c} logits PCC {pc_:.6f}")
            tok = read_i32(t_out)[:, 0, :B]
            dbg = read_i32(t_dbg)[:, :B]
            print("tokens chip0", tok[0].tolist())
            if not (tok[0] == tok[1]).all():
                fails.append("greedy tokens differ between chips")
            if not (dbg[0] == dbg[1]).all():
                fails.append("debug top-32 differ between chips")
            dv = torch.from_numpy(dbg[0, :, :32].astype(np.uint32).view(np.float32).copy())
            di = torch.from_numpy(dbg[0, :, 32:].copy())
            # device candidates == top-32 of the device's own full logits (exact)
            dt_v, dt_i = dev.topk(32, dim=-1)
            own = sum(int(set(di[r].tolist()) != set(dt_i[r].tolist())) for r in range(B))
            print(
                f"device top-32 vs top-32 of device full logits: {own} rows differ (set), values equal: {torch.equal(dv.sort(-1).values, dt_v.sort(-1).values)}"
            )
            if own:
                fails.append(f"merge: {own} rows differ from device full-logit top-32")
            # vs fp32: sets equal except near-ties (ids whose fp32 logit is within tol of the 32nd)
            tol = float(os.environ.get("TIETOL", "0.05"))
            bad = 0
            nmis = 0
            for r in range(B):
                s_dev, s_ref = set(di[r].tolist()), set(gtop_i[r].tolist())
                diff = s_dev ^ s_ref
                nmis += len(diff) // 2
                kth = gtop_v[r, 31].item()
                for t in diff:
                    if abs(gl[r, t].item() - kth) > tol:
                        bad += 1
            print(f"top-32 vs fp32: {nmis} swapped pairs over {B} rows, {bad} outside near-tie tol {tol}")
            if bad:
                fails.append(f"top-32 set mismatch beyond near-ties: {bad}")
            am = gl.argmax(-1)
            gap = (gtop_v[:, 0] - gtop_v[:, 1]).numpy()
            gbad = [(r, int(tok[0][r]), int(am[r]), float(gap[r])) for r in range(B) if tok[0][r] != am[r]]
            print(f"greedy == fp32 argmax: {B-len(gbad)}/{B}; mismatches (row, dev, ref, ref top1-top2 gap): {gbad}")
            if any(g[3] > tol for g in gbad):
                fails.append("greedy token mismatch beyond near-tie")
            # ---- sampling: bit-exact vs host model, both chips, counters, large seeds, unseeded
            cases = [
                ("T1.0 k20 p0.95", dict(temperature=1.0, top_k=20, top_p=0.95), [1234 + r for r in range(32)]),
                (
                    "T0.6 k20 p0.95 seeds>2^40",
                    dict(temperature=0.6, top_k=20, top_p=0.95),
                    [2**40 + 77 * r for r in range(32)],
                ),
                (
                    "T1.0 k32 p1 min_p0.05 seed 2^63-1",
                    dict(temperature=1.0, top_k=32, top_p=1.0, min_p=0.05),
                    [2**63 - 1 - r for r in range(32)],
                ),
                ("unseeded T1.0 k20", dict(temperature=1.0, top_k=20, top_p=0.95), None),
            ]
            for name, kw, seeds in cases:
                par = make_params(B, seeds=seeds, **kw)
                ok, nstep, draws = True, 3, []
                for step in range(nstep):
                    run(par if step == 0 else None)
                    ttnn.synchronize_device(md)
                    tok = read_i32(t_out)[:, 0, :B]
                    dbg = read_i32(t_dbg)[:, :B]
                    pr = read_par()[0]
                    if not (tok[0] == tok[1]).all():
                        ok = False
                        fails.append(f"{name}: chips differ")
                    for r in range(B):
                        prow = [int(v) & 0xFFFFFFFF for v in par[r]]
                        prow[7] = step
                        bits = [int(v) & 0xFFFFFFFF for v in dbg[0, r, :32]]
                        i = host_sample(bits, prow)
                        if int(dbg[0, r, 32 + i]) != int(tok[0][r]):
                            ok = False
                        if int(pr[r, 7]) != step + 1:
                            ok = False
                    draws.append(tok[0].copy())
                distinct = len({tuple(d.tolist()) for d in draws})
                print(
                    f"sampling [{name}]: host bit-exact & chips equal & counter advanced: {ok}; distinct draws over {nstep} steps: {distinct}; tokens step0 {draws[0][:8].tolist()}"
                )
                if not ok:
                    fails.append(f"sampling {name} not bit-exact")
        elif mode == "dist":
            from scipy.stats import chisquare

            for T in (1.0, 0.6):
                seeds = [9_000_000_000 + 1000 * r for r in range(32)]
                par = make_params(32, temperature=T, top_k=20, top_p=0.95, seeds=seeds)
                counts = {}
                bits = None
                for step in range(nrep):
                    run(par if step == 0 else None)
                    if step == 0:
                        ttnn.synchronize_device(md)
                        dbg = read_i32(t_dbg)
                        bits = dbg[0, 0, :32].copy()
                        ids = dbg[0, 0, 32:].copy()
                    tok = read_i32(t_out)[:, 0, :32]
                    assert (tok[0] == tok[1]).all(), "chips differ"
                    for t in tok[0].tolist():
                        counts[t] = counts.get(t, 0) + 1
                lv = bits.astype(np.uint32).view(np.float32).astype(np.float64)[:20] / T
                pr = np.exp(lv - lv.max())
                pr /= pr.sum()
                keep = np.concatenate([[0.0], np.cumsum(pr)[:-1]]) < 0.95
                pr = np.where(keep, pr, 0)
                pr /= pr.sum()
                n = sum(counts.values())
                obs = np.array([counts.get(int(i), 0) for i in ids[:20]], dtype=np.float64)
                outside = n - obs.sum()
                m = pr > 0
                exp_ = pr[m] * n
                cs = chisquare(obs[m], exp_)
                print(
                    f"dist T={T}: {n} draws, {m.sum()} tokens in support, outside support {outside}, chi2 {cs.statistic:.1f} p {cs.pvalue:.3f}"
                )
                print("   expected", np.round(exp_[:8]).tolist(), " observed", obs[m][:8].tolist())
                if cs.pvalue < 1e-3 or outside:
                    fails.append(f"dist T={T}: chi2 p {cs.pvalue}, outside {outside}")
        else:  # perf: CONFIGS="R:W:NBUF:RNOC,..." swept in one process
            par = make_params(B, temperature=1.0, top_k=20, top_p=0.95, seeds=[r for r in range(32)])
            cfgs = os.environ.get("CONFIGS", f"{R}:{W}:{NBUF}:{rnoc}").split(",")
            for cfg in cfgs:
                parts = cfg.split("/")
                v = [int(x) for x in parts[0].split(":")]
                for kv in parts[1:]:  # per-config env overrides, e.g. /BANKROWS=0:2;4:5
                    key, val = kv.split("=", 1)
                    os.environ[key] = val.replace(";", ",")
                plan = Plan(md, *v[:4])
                if len(v) > 4:
                    plan.dfl, plan.gate, plan.kc = v[4], v[5], v[6]
                if len(v) > 7:
                    B = v[7]
                    par = make_params(B, temperature=1.0, top_k=20, top_p=0.95, seeds=[r for r in range(32)])
                print(
                    f"=== config {cfg}: R={v[0]} W={v[1]} NBUF={v[2]} RNOC={v[3]} DFL={plan.dfl} GATE={plan.gate} KC={plan.kc} B={B} ({plan.L} LM cores)"
                )
                mpds[:] = build(md, plan, B, ts, tens, dbg_logits, gsems)
                run(par)
                ttnn.synchronize_device(md)
                t0 = time.time()
                for _ in range(nrep):
                    run()
                ttnn.synchronize_device(md)
                print(f"avg wall per launch (untraced, incl. dispatch): {(time.time()-t0)/nrep*1e6:.1f} us")
                report_ts(ts_read(ts, md), plan, B)
            return
        # ---- timestamps (last launch)
        st = ts_read(ts, md)
        report_ts(st, plan, B)
    finally:
        ttnn.close_mesh_device(md)
    print("FAILS:", fails if fails else "none")
    print("PASS" if not fails else "FAIL")


def report_ts(st, plan, B):
    allc = [(x, y) for y in range(GRID_Y) for x in range(GRID_X)]
    ci = {c: i for i, c in enumerate(allc)}
    lm = [ci[(x, y)] for x, y, *_ in plan.lm]
    hc = [ci[c] for c in plan.hc]
    hub, xc = ci[HUB], ci[plan.xc]
    mg = sorted({ci[c] for c in plan.mergers[:B]})
    us = lambda v: v / TICK_HZ * 1e6  # noqa: E731
    lm_bytes = 2048 * VL // 1024 * 1088  # bfp8 tiles
    for c in range(st.shape[0]):
        s = st[c]
        t0 = s[:, 0, 0][s[:, 0, 0] > 0].min()
        rel = lambda v: us(v - t0)  # noqa: E731
        nc, br = s[:, 0, :], s[:, 1, :]
        lm_done = nc[lm, 3].max()
        t_end = br[xc, 5]
        print(f"chip{c} timeline (us from first core start):")
        print(f"  mixer inputs read (hc NCRISC) min/max {rel(nc[hc,1].min()):.1f}/{rel(nc[hc,1].max()):.1f}")
        print(
            f"  start spread {rel(nc[:, 0].max()):.1f}; mixer: hc r recv max {rel(br[hc,1].max()):.1f}, h recv max {rel(br[hc,2].max()):.1f}, bin sent max {rel(br[hc,3].max()):.1f}; hub hs gathered {rel(br[hub,3]):.1f}, hs mcast done {rel(br[hub,4]):.1f}"
        )
        print(
            f"  LM: first block in (median) {rel(np.median(nc[lm,2])):.1f}; hs at LM cores max {rel(br[lm,4].max()):.1f}; weight stream done min/med/max {rel(nc[lm,3].min()):.1f}/{rel(np.median(nc[lm,3])):.1f}/{rel(lm_done):.1f} -> {lm_bytes/us(lm_done - t0)/1e3:.0f} GB/s over [start, last read]"
        )
        print(
            f"  scan done min/med/max {rel(br[lm,5].min()):.1f}/{rel(np.median(br[lm,5])):.1f}/{rel(br[lm,5].max()):.1f}; lists sent max {rel(br[lm,6].max()):.1f}"
        )
        print(
            f"  merger: lists in {rel(br[mg,10].max()):.1f}, merged {rel(br[mg,11].max()):.1f}, sorted {rel(br[mg,7].max()):.1f}"
        )
        print(
            f"  merge done max {rel(br[mg,7].max()):.1f}; xc gathered {rel(nc[xc,4]):.1f}, fabric sent {rel(nc[xc,5]):.1f}, remote recv {rel(nc[xc,6]):.1f}; tokens sent max {rel(br[mg,9].max()):.1f}; token in DRAM {rel(t_end):.1f}"
        )
        # per-bank stream end
        by_bank = {}
        for x, y, b, c0, n in plan.lm:
            by_bank.setdefault(b, []).append(rel(nc[ci[(x, y)], 3]))
        print("  stream done per bank (max):", {b: round(max(v), 1) for b, v in sorted(by_bank.items())})
        if os.environ.get("PERCORE"):
            for b, v in sorted(by_bank.items()):
                print(
                    f"    bank {b}:", [(x, y, round(rel(nc[ci[(x, y)], 3]), 1)) for x, y, bb, *_ in plan.lm if bb == b]
                )
        floor = lm_bytes / 512e9 * 1e6
        print(
            f"  TOTAL {rel(t_end):.1f} us; LM-head DRAM floor {floor:.1f} us @512 GB/s ({lm_bytes/480e9*1e6:.1f} @480) -> {rel(t_end)/floor:.3f}x floor"
        )


if __name__ == "__main__":
    main()
