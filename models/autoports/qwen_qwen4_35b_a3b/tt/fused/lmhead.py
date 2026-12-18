# SPDX-License-Identifier: Apache-2.0
"""Fused decode tail (kernels/test_lmhead.cpp): final HC mixer -> LM head -> per-core top-32 -> 2-chip exchange ->
integer sampler -> token ids in DRAM. See docs/LMHEAD_STAGE.md.

LmHead(shared, L, B, hin, params, out_tokens) builds the program (both parity variants); run(par=0) launches it.
make_params() builds the [32, 16] int32 sampling-params rows; host_sample() is the bit-exact host model of the sampler.
Tuning knobs (env, defaults = measured best): DFL, GATE, KC, BANKROWS, RB, RNB, PLACE, ROWSWAP, FID, DBG_TOPK.
"""
import os

import numpy as np
import torch
from tt.fused.common import GRID_X, GRID_Y, CBAlloc, crs, f32_bits
from tt.weights import TP

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/test_lmhead.cpp"
VOCAB = 248320
VL = VOCAB // TP  # 124160 per chip
NT = VL // 32  # 3880 column tiles per chip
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
    for kv in filter(None, os.environ.get("BANKROWS", "0:2,4:5").split(",")):  # e.g. "0:2,4:5"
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
        # bound-board core (NCRISC, after its mixer input reads): a non-leader mixer core outside the LM rows
        lm_rows = {y for _, y, *_ in self.lm}
        self.bd = next(c for c in self.hc if c not in self.leaders and c[1] not in lm_rows and c != self.xc)
        self.bound = int(os.environ.get("BOUND", "1"))
        self.mergers = [self.lm[(r * self.L) // 32][:2] for r in range(32)]


def cc(c):
    return ttnn.CoreCoord(c[0], c[1])


def build(md, plan, B, ts, tens, dbg_logits, gsems, nlink_sel=0, dbg_topk=None):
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
        ("bd", "fp32", 2),  # bound board: 64 slots x 32 rows int32 keys (used on the board core)
        ("bnd", "bf16", 1),  # per-row bounds (multicast by the board core; first 128 B)
    ]:
        cb.add(name, fmt, n)
    shared = cb.total
    # 2. mixer
    hc_crs = crs(hc_set)
    mix_hc = 0
    for name, fmt, n, cores in [
        ("cst", "bf16", 12, mix_set),
        ("x", "fp32", 4, hc_crs),  # final hyper state, fp32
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
    cb.add("mx", "bf16", 1, lm_crs)
    cb.add("l2", "fp32", 4, lm_crs)  # logits copy for the SFPU row-max reduce
    cb.add("rm", "fp32", 16, lm_crs)  # row maxima (column 0), one per logits tile
    lm_own = plan.NBUF * 64 * plan.W * 1088 + 36 * 4096 + 6 * 2048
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
        "sem_bdn",
        "sem_bdc",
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
    # bound board multicast: the rows holding LM cores (the board core sits below them)
    ys = [y for _, y, *_ in plan.lm]
    assert plan.bd[1] > max(ys) or plan.bd[1] < min(ys)
    bd_n, r0, r1 = noc(plan.bd), noc((0, min(ys))), noc((GRID_X - 1, max(ys)))
    r_n = GRID_X * (max(ys) - min(ys) + 1)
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
        tr[(x, y)] = [ncol, B]
    for r, c in enumerate(plan.mergers):
        pc[c][8] = r
    roles = [
        UnifiedCompileTimeCoreDescriptor("is_lm", lm_crs, 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hc", hc_crs, 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_leader", crs([cc(c) for c in plan.leaders]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hub", crs([cc(HUB)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_xc", crs([cc(plan.xc)]), 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_bd", crs([cc(plan.bd)]), 1, 0),
    ]
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("FID", "HiFi4")),
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )
    # the logits copy goes straight to DEST (exact fp32 row maxima)
    ccfg.unpack_to_dest_mode = [
        ttnn.UnpackToDestMode.UnpackToDestFp32 if i == cb.ids["l2"] else ttnn.UnpackToDestMode.Default
        for i in range(64)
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
                1 if dbg_logits else int(dbg_topk if dbg_topk is not None else os.environ.get("DBG_TOPK", "1")),
            ] + mtab
            assert len(common) == 31 + 64
            common += [bd_n.x, bd_n.y, r0.x, r0.y, r1.x, r1.y, r_n, plan.bound]
            assert len(common) == 103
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
                trisc_compute_config=ccfg,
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


def _dev_i32(t, md):
    x = ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def params_tensor(md, p=None):
    """Persistent [32, 16] int32 ROW_MAJOR params tensor (replicated)."""
    return _dev_i32(to_i32(p if p is not None else make_params(32, temperature=0.0)), md)


def tokens_tensor(md):
    """Persistent [1, 32] int32 ROW_MAJOR token-id tensor (replicated; both chips get the same ids)."""
    return _dev_i32(torch.zeros(1, 32, dtype=torch.int32), md)


def write_params(t_par, p, md):
    """Host -> device update of the params rows (outside the trace, when the batch or sampling settings change)."""
    host = ttnn.from_torch(
        to_i32(p), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
    )
    ttnn.copy_host_to_device_tensor(host, t_par)


class LmHead:
    """Decode tail of one step.

    shared: tt.fused.gdn_layer.GdnShared (cst, ts); L: tt.weights.WeightLoader; B: users (1..32);
    hin: final hyper state [32, 8192] fp32 TILE per chip (sharded [64, 8192] with identical halves, or replicated);
    params: params_tensor(); out_tokens: tokens_tensor().
    dbg_topk: also write the final top-32 per row to self.dbg ([32, 64] int32: fp32 bits, ids).
    dbg_logits: also write the full logits to self.lg (fp32 TILE [32, 124160] per chip; chip c = vocab half c).
    One parity variant suffices in the decode (the layer all-reduces order the chips); alternate run(0) / run(1)
    only when the tail is launched back-to-back on its own.
    """

    def __init__(self, shared, L, B, hin, params, out_tokens, dbg_topk=False, dbg_logits=False, plan=None):
        from tt.weights import load_hc

        md = shared.md
        self.md, self.B = md, B
        self.plan = plan or Plan(md, 8, 4, 2, 0)
        hcw = load_hc(L, "hyper_connection_mixer.", "final_hc", with_inject=False)
        self.lm = L.load_head() if hasattr(L, "load_head") else _load_lm(L)
        self.dbg = _dev_i32(torch.zeros(32, 64, dtype=torch.int32), md)
        x = ttnn.from_torch(
            torch.zeros(32, VL if dbg_logits else 32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        self.lg = ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.gsems = [ttnn.create_global_semaphore(md, crs([cc(self.plan.xc)]), 0) for _ in range(2)]
        tens = (hin, shared.cst, hcw, self.lm, params, out_tokens, self.dbg, self.lg)
        self.progs = build(md, self.plan, B, shared.ts, tens, dbg_logits, self.gsems, dbg_topk=dbg_topk)
        self.io = [hin, shared.cst, hcw.nw, hcw.Wd, hcw.Wu, self.lm, params, out_tokens, self.dbg, self.lg, shared.ts]

    def run(self, par=0):
        ttnn.generic_op(self.io, self.progs[par])


def _load_lm(L):
    def b_lm(ch):
        return L.raw("lm_head.weight")[ch * VL : (ch + 1) * VL].float().T.contiguous()

    from tt.weights import BFP8

    return L.put("lm_head", lambda: torch.cat([b_lm(c) for c in range(TP)], 0), BFP8, True)
