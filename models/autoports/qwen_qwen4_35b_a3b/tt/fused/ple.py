# SPDX-License-Identifier: Apache-2.0
"""Fused PLE decode program of layer 1 (kernels/ple_layer.cpp) and its host side. See docs/PLE_STAGE.md.

PleLayer(shared, L, B, hin, hout, emb, conv_state): builds the program; run() launches it (traceable: fixed tensors).
PleHost(ref): per step, n-gram ids from (new token, last 2 tokens) per slot and the row gather from the host tables;
emb_step() returns the [32, 2048] bf16 rows to copy into the emb device tensor (write_emb).
"""
import math
import os
import time

import numpy as np
import torch
from tt.fused.common import GRID_X, GRID_Y, CBAlloc, crs, f32_bits
from tt.fused.lmhead import bank_rows

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/ple_layer.cpp"
HUB = (10, 9)
EPS = 1e-6
H, HC = 2048, 4
C = H * HC
NSTATE = 9


def cc(c):
    return ttnn.CoreCoord(c[0], c[1])


def ple_consts():
    """[32, 21*32] bf16: E_c (ones in col c, c < 13), Sh_k (k < 3: [4k+s, s] = 1), Bc12 ([12, s] = 1, s < 4),
    P_s ([s, 0] = 1, s < 4)."""
    tiles = []
    for c in range(13):
        e = torch.zeros(32, 32)
        e[:, c] = 1
        tiles.append(e)
    for k in range(3):
        t = torch.zeros(32, 32)
        for s in range(4):
            t[4 * k + s, s] = 1
        tiles.append(t)
    t = torch.zeros(32, 32)
    t[12, :4] = 1
    tiles.append(t)
    for s in range(4):
        t = torch.zeros(32, 32)
        t[s, 0] = 1
        tiles.append(t)
    return torch.cat(tiles, 1)


def _dev(t, md, dt):
    x = ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def pack_ple_weights(wk, wv, c):
    """Chip c's bank-packed weights. wk [2048, 8192] (= key_proj^T), wv [2048, 2048] -> [32, 12288*32]: interleaved
    page P = (jl*192 + k*3 + q)*8 + b holds tile (k, (2c + q)*64 + j) of wk (q < 2: the chip's streams 2c, 2c+1) or
    (k, j) of wv (q = 2), j = 8 jl + b: worker j's 192 tiles are contiguous in bank j % 8."""
    wt = wk.reshape(64, 32, 256, 32).permute(0, 2, 1, 3)  # [k, n, 32, 32]
    vt = wv.reshape(64, 32, 64, 32).permute(0, 2, 1, 3)
    jl, k, q, b = torch.meshgrid(torch.arange(8), torch.arange(64), torch.arange(3), torch.arange(8), indexing="ij")
    P = (((jl * 64 + k) * 3 + q) * 8 + b).reshape(-1)
    j = (8 * jl + b).reshape(-1)
    k, q = k.reshape(-1), q.reshape(-1)
    out = torch.empty(64 * 192, 32, 32)
    mk = q < 2
    out[P[mk]] = wt[k[mk], (2 * c + q[mk]) * 64 + j[mk]]
    out[P[~mk]] = vt[k[~mk], j[~mk]]
    return out.permute(1, 0, 2).reshape(32, 64 * 192 * 32)


def load_ple_decode(L, li):
    """Decode-side PLE tensors (replicated): bank-packed Wk|Wv, (1+wk)(1+wq), 1+wc, conv taps."""
    pf = f"layers.{li}.ple."
    key = f"L{li}.ple"
    raw = lambda n: L.raw(pf + n).float()  # noqa: E731

    def b_wqk():
        t = torch.zeros(32, C)
        t[0] = (1 + raw("norm_key.weight")) * (1 + raw("norm_query.weight"))
        return t

    def b_wc():  # tile row 0: 1 + wc; tile row 1: (1 + wc) * conv tap 3
        t = torch.zeros(64, C)
        t[0] = 1 + raw("norm_conv.weight")
        t[32] = t[0] * raw("conv1d.weight")[:, 0, 3]
        return t

    def b_cw():  # tile row t: row 0 = conv tap t
        w = raw("conv1d.weight")[:, 0, :]  # [C, 4]
        t = torch.zeros(4 * 32, C)
        for k in range(4):
            t[32 * k] = w[:, k]
        return t

    return dict(
        wp=L.put(
            f"{key}.dec_wpack_split",
            lambda: torch.cat(
                [pack_ple_weights(raw("key_proj.weight").T, raw("value_proj.weight").T, c) for c in range(2)], 0
            ),
            ttnn.bfloat8_b,
            True,
        ),
        wqk=L.put(f"{key}.dec_wqk", b_wqk, ttnn.float32, False),
        wc=L.put(f"{key}.dec_wc2", b_wc, ttnn.float32, False),
        cw=L.put(f"{key}.dec_cw", b_cw, ttnn.bfloat16, False),
    )


class Plan:
    """64 workers: 8 per DRAM bank on the bank's row (tt.fused.lmhead.bank_rows); worker j = 8 i + bank reads only
    from bank j % 8 (hidden column tile j of all 4 streams: Wk columns s*64 + j, Wv column j)."""

    def __init__(self, md):
        readers = bank_rows(md, 8, ttnn.NOC.NOC_0)
        self.wk = [None] * 64
        for b in range(8):
            for i, c in enumerate(readers[b][:8]):
                self.wk[8 * i + b] = c
        rnb = dict(tuple(int(v) for v in kv.split(":")) for kv in filter(None, os.environ.get("RNB", "0:1").split(",")))
        self.rn = [rnb.get(j % 8, 0) for j in range(64)]
        self.kc = int(os.environ.get("PLE_KC", "8"))
        self.dfl = int(os.environ.get("PLE_DFL", "4"))
        self.se = int(os.environ.get("PLE_SE", "1"))
        self.wlate = int(os.environ.get("PLE_WLATE", "1"))


def build(md, plan, t, ts, par, rx, gsem):
    allc = [(x, y) for y in range(GRID_Y) for x in range(GRID_X)]
    all_crs = crs([cc(c) for c in allc])
    wk_crs = crs([cc(c) for c in plan.wk])
    hub_crs = crs([cc(HUB)])
    wh_crs = crs([cc(c) for c in plan.wk] + [cc(HUB)])
    cb = CBAlloc(all_crs)
    for name, fmt, n in [
        ("emb", "bf16", 64),
        ("g", "fp32", 8),
        ("pr", "fp32", 8),
        ("lp", "fp32", 8),
        ("ts", "bf16", 2),
    ]:
        cb.add(name, fmt, n)
    cb.add("cst", "bf16", 21, wh_crs)
    for name, fmt, n in [
        ("w", "bfp8", 64 * 3),
        ("h", "fp32", 4),
        ("hd", "fp32", 4),
        ("wqk", "fp32", 4),
        ("wc", "fp32", 4),
        ("cw", "bf16", 12),
        ("st", "bf16", 36),
        ("key", "fp32", 2),
        ("val", "fp32", 1),
        ("a", "fp32", 2),
        ("sq", "fp32", 7),
        ("part", "fp32", 1),
        ("gv", "fp32", 4),
        ("t", "fp32", 4),
        ("cp", "fp32", 4),
        ("wc3", "fp32", 4),
        ("ls", "fp32", 1),
        ("cinb", "bf16", 4),
        ("out", "fp32", 4),
    ]:
        cb.add(name, fmt, n, wk_crs)
    l1_wk = cb.total
    cb.add("hs", "fp32", 1, hub_crs)
    cb.add("hx", "fp32", 4, hub_crs)
    cb.add("hy", "fp32", 2, hub_crs)
    cb.add("rx", "fp32", 1, hub_crs)
    cb.add("act", "bf16", 1, wk_crs)
    cb.add("hs2", "fp32", 1, hub_crs)
    # residual operands go straight to DEST (exact fp32: out = h + gv + silu(conv) on the SFPU)
    udest = {cb.ids[n] for n in ("hd", "gv", "cp")}
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("PLE_FID", "HiFi4")),
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )
    ccfg.unpack_to_dest_mode = [
        ttnn.UnpackToDestMode.UnpackToDestFp32 if i in udest else ttnn.UnpackToDestMode.Default for i in range(64)
    ]
    sems = ["sem_emb", "sem_pr", "sem_g", "sem_lp"]
    named = (
        cb.named_args()
        + [(s, i) for i, s in enumerate(sems)]
        + [("kc", plan.kc), ("dfl", plan.dfl), ("se", plan.se), ("wlate", plan.wlate)]
    )
    noc = lambda c: md.worker_core_from_logical_core(cc(c))  # noqa: E731
    hub_n = noc(HUB)
    a0, a1, b0, b1 = noc((0, 0)), noc((10, 8)), noc((0, 9)), noc((9, 9))
    common = [
        t["hin"].buffer_address(),
        t["emb"].buffer_address(),
        t["wp"].buffer_address(),
        t["wp"].buffer_address(),
        t["wqk"].buffer_address(),
        t["wc"].buffer_address(),
        t["cw"].buffer_address(),
        t["st"].buffer_address(),
        t["hout"].buffer_address(),
        t["cst"].buffer_address(),
        ts.buffer_address(),
        hub_n.x,
        hub_n.y,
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
    ]
    cidx = {c: i for i, c in enumerate(allc)}
    pc = {c: [cidx[c], 0, 0, 0, 0] for c in allc}
    for j, c in enumerate(plan.wk):
        ln = noc(plan.wk[8 * (j // 8)])
        pc[c][1:5] = [j, plan.rn[j], ln.x, ln.y]
    rt = [(cc(c), pc[c]) for c in allc]
    roles = [
        UnifiedCompileTimeCoreDescriptor("is_wk", wk_crs, 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_hub", hub_crs, 1, 0),
        UnifiedCompileTimeCoreDescriptor("is_lead", crs([cc(plan.wk[8 * g]) for g in range(8)]), 1, 0),
    ]
    mpd = ttnn.MeshProgramDescriptor()
    for col in range(md.get_num_devices()):
        ccom = common + [
            col,
            rx.buffer_address() + 4096 * par,
            ttnn.get_global_semaphore_address(gsem),
            t["active"].buffer_address() if t.get("active") is not None else 0,
        ]
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=all_crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=ccom,
            brisc_common_runtime_args=ccom,
            trisc_common_runtime_args=[f32_bits(EPS), col],
            trisc_compute_config=ccfg,
            unified_compile_time_core_descriptors=roles,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rt, brisc_args=rt, trisc_args=[(cc(c), [0]) for c in allc]
            ),
            noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
        )
        kr = ukd.get_kernel_descriptors()
        sem_d = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(len(sems))]
        prog = ttnn.ProgramDescriptor(kernels=kr.kernels, cbs=cb.descs, semaphores=sem_d)
        coord, other = ttnn.MeshCoordinate(0, col), ttnn.MeshCoordinate(0, 1 - col)
        g = kr.get_group_by_arg("is_hub", 1)
        hc_ = cc(HUB)
        args = prog.kernels[g.ncrisc_kernel_index].runtime_args[hc_.x][hc_.y]
        assert len(args) == 5
        src, dst = md.get_fabric_node_id(coord), md.get_fabric_node_id(other)
        args.extend([int(dst.mesh_id), int(dst.chip_id)])
        args.extend(ttnn.setup_fabric_connection(md, src, dst, 0, prog, hc_))
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return mpd, l1_wk


class PleLayer:
    """PLE of layer L (decode, B users in rows 0..B-1; all 32 slot rows are computed and their state shifted).

    shared: GdnShared (ts); L: WeightLoader; hin / hout: [32, 8192] fp32 TILE per chip (sharded [64, 8192]
    with identical halves, or replicated); emb: emb_tensor(md) written by the host each step; conv_state: Qwen4State.ple_conv[li]
    ([9, 1, 32, 8192] bf16 TILE per chip, oldest row first; shifted in place).
    active: optional tt.fused.common.active_tensor(md). Slots with 0 keep their conv-state rows bit-identical (no shift,
    no new row); their hout rows are don't-care. None: every slot is active."""

    def __init__(self, shared, L, B, hin, hout, emb, conv_state, li=1, active=None):
        md = shared.md
        self.md, self.B = md, B
        self.plan = Plan(md)
        w = load_ple_decode(L, li)
        self.cst = _dev(ple_consts(), md, ttnn.bfloat16)
        self.t = dict(hin=hin, hout=hout, emb=emb, st=conv_state, cst=self.cst, active=active, **w)
        # receive slots for the other chip's partial sums: persistent L1 on the hub (2 parity slots of 4 KB), so a
        # remote write never lands in another program's CBs; global semaphores reset by the receiver
        self.rx = ttnn.from_torch(
            torch.zeros(128, 32, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(crs([cc(HUB)]), [128, 32], ttnn.ShardOrientation.ROW_MAJOR),
            ),
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        self.gsems = [ttnn.create_global_semaphore(md, crs([cc(HUB)]), 0) for _ in range(2)]
        built = [build(md, self.plan, self.t, shared.ts, par, self.rx, self.gsems[par]) for par in range(2)]
        self.progs = [b[0] for b in built]
        self.l1_wk = built[0][1]
        self.io = [hin, emb, w["wp"], w["wqk"], w["wc"], w["cw"], conv_state, hout, self.cst, shared.ts, self.rx]
        if active is not None:
            self.io.append(active)

    def run(self, par=0):
        """par: exchange slot. One parity is enough inside the decode (the layer all-reduces order the chips);
        alternate 0 / 1 when the program is launched back-to-back on its own."""
        ttnn.generic_op(self.io, self.progs[par])


def emb_tensor(md):
    """Persistent [32, 2048] bf16 TILE emb tensor (replicated)."""
    return _dev(torch.zeros(32, H), md, ttnn.bfloat16)


def write_emb(t_emb, emb, md):
    """Host -> device copy of the step's [32, 2048] emb rows (rows >= B zero)."""
    host = ttnn.from_torch(
        emb.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
    )
    ttnn.copy_host_to_device_tensor(host, t_emb)


class PleHost:
    """Host side of the decode PLE: n-gram ids per slot and the gather of the table rows.

    ref: reference Qwen4Ref (host tables, mmap). ctx[slot] = last 2 token ids (EOS-padded for a fresh sequence);
    prefill leaves it in Qwen4State.ple_ctx, which can be passed as ctx."""

    def __init__(self, ref, li=1, ctx=None, preload=False):
        self.ref, self.li = ref, li
        c = ref.cfg
        self.eos, self.n, self.hpn = c.eos, c.ngram_size, c.heads_per_ngram
        assert self.n == 3
        self.mult, self.sizes, self.offs, shards, self.ssz = ref._ple_meta(li)
        # int16 views of the bf16 table shards; preload copies them into RAM (41 GB for layer 1): a random row from
        # the mmap costs a disk read when not in the page cache (~70 ms for 512 cold rows vs ~0.3 ms from RAM)
        self.tab = [s.view(torch.int16).numpy() for s in shards]
        if preload:
            t0 = time.perf_counter()
            self.tab = [np.array(a) for a in self.tab]
            self.t_preload = time.perf_counter() - t0
        self.ctx = ctx if ctx is not None else {}
        self.t_ids = self.t_gather = 0.0

    def gather(self, ids):
        """ids [n, 16] -> [n, 2048] fp32 (bf16 values); == reference ple_lookup."""
        flat = ids.reshape(-1).numpy()
        sh, loc = flat // self.ssz, flat % self.ssz
        out = np.empty((flat.size, self.tab[0].shape[1]), np.int16)
        order = np.argsort(sh, kind="stable")
        for grp in np.split(order, np.flatnonzero(np.diff(sh[order])) + 1):
            out[grp] = self.tab[sh[grp[0]]][loc[grp]]
        return torch.from_numpy(out).view(torch.bfloat16).float().reshape(ids.shape[0], -1)

    def fresh(self, slot):
        self.ctx[slot] = torch.full((2,), self.eos, dtype=torch.long)

    def ids(self, tokens):
        """tokens: {slot: new token id} -> (slots, ids [n, 16] int64); advances ctx. Same as reference ngram_ids for
        one new token: s1 = previous token, s2 = the one before unless the previous token is EOS (then EOS)."""
        slots = sorted(tokens)
        tok = torch.tensor([tokens[s] for s in slots], dtype=torch.long)
        cx = torch.stack([self.ctx.get(s, torch.full((2,), self.eos, dtype=torch.long)) for s in slots])
        s1 = cx[:, 1]
        s2 = torch.where(s1 == self.eos, torch.full_like(s1, self.eos), cx[:, 0])
        m = self.mult
        x2 = torch.bitwise_xor(tok * m[0], s1 * m[1])
        x3 = torch.bitwise_xor(x2, s2 * m[2])
        h = self.hpn
        ids = torch.cat(
            [
                torch.remainder(x2[:, None], self.sizes[None, :h]) + self.offs[None, :h],
                torch.remainder(x3[:, None], self.sizes[None, h : 2 * h]) + self.offs[None, h : 2 * h],
            ],
            1,
        )
        for i, s in enumerate(slots):
            self.ctx[s] = torch.stack([s1[i], tok[i]])
        return slots, ids

    def emb_step(self, tokens):
        """tokens: {slot: new token} -> [32, 2048] fp32 (bf16 values) emb rows, zero for absent slots."""
        t0 = time.perf_counter()
        slots, ids = self.ids(tokens)
        t1 = time.perf_counter()
        rows = self.gather(ids)
        out = torch.zeros(32, H)
        out[slots] = rows
        self.t_ids += t1 - t0
        self.t_gather += time.perf_counter() - t1
        return out


def golden_step(Lw, li, h, emb, st):
    """fp32 reference of one decode step. h [n, 8192], emb [n, 2048], st [9, n, 8192] -> (out, new state)."""
    pf = f"layers.{li}.ple."
    W = lambda n: Lw.raw(pf + n).float()  # noqa: E731
    n = h.shape[0]

    def rms1p(x, w):
        xs = x.view(n, -1, H)
        return (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + EPS)).reshape(x.shape) * (1 + w)

    key = emb @ W("key_proj.weight").T
    val = emb @ W("value_proj.weight").T
    kn = rms1p(key, W("norm_key.weight")).view(n, HC, H)
    qn = rms1p(h, W("norm_query.weight")).view(n, HC, H)
    d = (kn * qn).sum(-1) / math.sqrt(H)
    gate = d.abs().clamp_min(1e-6).sqrt() * d.sign()
    gv = (torch.sigmoid(gate)[..., None] * val[:, None, :]).reshape(n, C)
    cin = rms1p(gv, W("norm_conv.weight"))
    w = W("conv1d.weight")[:, 0, :]
    conv = w[:, 0] * st[0] + w[:, 1] * st[3] + w[:, 2] * st[6] + w[:, 3] * cin
    out = h + gv + torch.nn.functional.silu(conv)
    return out, torch.cat([st[1:], cin[None]], 0)
