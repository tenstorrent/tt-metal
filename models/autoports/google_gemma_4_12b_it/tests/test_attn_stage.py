# SPDX-License-Identifier: Apache-2.0
"""Attention stage (tt/attn_stage.py) standalone: M-core stand-ins send raw q/k/v tiles, the stage runs, the output
tiles in the M attn buffer are compared with fp32 references.

golden cases: real layer activations (work/goldens/short/<text>), cache pre-filled with the golden K/V of earlier
positions, output vs HF attn_out_pre_oproj. random cases: random raw q/k/v and cache (long contexts), output vs an
fp32 torch reference on the dequantized cache. Run through scripts/devjob.sh:
  STALL_S=120 scripts/devjob.sh 900 log -- python -m models.autoports.google_gemma_4_12b_it.tests.test_attn_stage
"""
import argparse
import os
import time

import torch

import ttnn

from ..tt.attn_stage import OFF_HIN, OFF_KVP, OFF_QROWS, AttnStage, _l1_rm
from ..tt.cores import m_cores
from ..tt.l1cfg import device_kwargs
from ..tt.weights import Checkpoint, Gemma4Config, rope_cos_sin

GOLD = "/home/ttuser/bringup-gemma4-12b-p150/work/goldens/short"
KDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels")
AICLK_MHZ = 1350.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def gain(out, ref):
    out, ref = out.flatten().double(), ref.flatten().double()
    return (out @ ref / (ref @ ref)).item()


def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rope(x, cfg, full, pos):
    """x [..., hd] at integer position pos (HF rotate_half; full layers rotate the first n_rot of each half)."""
    hd = x.shape[-1]
    c, s = rope_cos_sin(cfg, full, torch.tensor([pos]))
    c, s = c[0], s[0]
    n = c.shape[0]
    h = hd // 2
    a, b = x[..., :n], x[..., h : h + n]
    y = x.clone()
    y[..., :n] = a * c - b * s
    y[..., h : h + n] = b * c + a * s
    return y


def face_tile(t16x32):
    """[16, 32] -> 512 values in tile face order (face 0 = cols 0..15, face 1 = cols 16..31)."""
    return t16x32.reshape(16, 2, 16).permute(1, 0, 2).reshape(-1)


def unface(v512):
    return v512.reshape(2, 16, 16).permute(1, 0, 2).reshape(16, 32)


def th_tile(t16x32, th):
    """[16, 32] -> the M engine's [th, 32] tile (face 0: th x 16, then face 1: th x 16), zero-padded to 512 values."""
    v = t16x32[:th].reshape(th, 2, 16).permute(1, 0, 2).reshape(-1)
    return torch.cat([v, torch.zeros(512 - v.numel())])


def th_for(B):
    th = int(os.environ.get("ATTN_TH", "0"))
    return th or (2 if B <= 2 else 4 if B <= 4 else 8 if B <= 8 else 16)


class Harness:
    def __init__(self, dev, cfg, max_pos):
        self.dev = dev
        self.cfg = cfg
        self.st = AttnStage(dev, cfg, max_pos=max_pos)
        self.m = m_cores(dev)
        self.col = self.st.col_cores
        # M attn buffer: 256 tiles [16,32] bf16, rows = users, logical attn column order
        self.attn = _l1_rm(dev, self.col, (16, 256 * 32))
        self.mscr = _l1_rm(dev, self.col, (17, 512))
        self.mdbg = _l1_rm(dev, self.col, (1, 32), dtype=ttnn.uint32)
        # the fused layer's L1 buffers start at ~694016 (lead, 2026-12-18): fill L1 down to there so the static CB
        # region of this stage is checked against the same limit
        floor = int(os.environ.get("ATTN_L1_FLOOR", "694016"))
        low = min(t.buffer_address() for t in (self.st.arena, self.attn, self.mscr, self.mdbg))
        self.filler = None
        if low > floor:
            n = ((low - floor) // 64) * 32
            self.filler = _l1_rm(dev, [self.m[0]], (1, n))
            log("L1 filler", n * 2, "bytes: lowest L1 buffer at", self.filler.buffer_address())
        self.ck = Checkpoint()

    def attn_tiles(self, n_tiles, th, core=0):
        """[16 users, n_tiles*32] (rows >= th zero) from the attn buffer ([th, 32] tiles) of M core `core`."""
        t = ttnn.to_torch(self.attn).float()  # [20*16, W]
        m = self.m[core]
        idx = [i for i, c in enumerate(self.col) if (c.x, c.y) == (m.x, m.y)][0]
        raw = t[idx * 16 : (idx + 1) * 16].reshape(-1)[: n_tiles * th * 32].reshape(n_tiles, 2, th, 16)
        out = torch.zeros(16, n_tiles * 32)
        out[:th] = raw.permute(2, 0, 1, 3).reshape(th, n_tiles * 32)
        return out, t

    def run(self, full, B, pos, raw, kc, vc, pt_dev, pos_dev, nw, delay=0, iters=1, th=16):
        st = self.st
        order = st.qkv_order(full)
        table = st.qkv_table(full)
        # source tiles, owner-major
        pages = []
        first = []
        for o in range(16):
            first.append(len(pages))
            for part, n in order[o]:
                pages.append(th_tile(raw[part][:, n * 32 : (n + 1) * 32], th))
        src = ttnn.from_torch(
            torch.stack(pages).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        kernels, cbs, sems, units = st.build_stage(
            full, B, kc, vc, pos_dev, pt_dev, nw, self.attn.buffer_address(), th=th, dbg=True
        )
        self.cb_peak = st.cb_bytes(cbs)
        margs = ttnn.RuntimeArgs()
        for o, c in enumerate(self.m):
            a = [
                src.buffer_address(),
                first[o],
                len(order[o]),
                delay,
                units,
                self.mdbg.buffer_address(),
                self.mscr.buffer_address(),
                th * 64,
            ]
            for xy, addr in table[o]:
                a += [xy, addr]
            margs[c.x][c.y] = a
        mcrs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.m])
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, "attn_test_m.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=mcrs,
                runtime_args=margs,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
        )
        colcrs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.col])
        sems.append(ttnn.SemaphoreDescriptor(id=0, core_ranges=colcrs, initial_value=0))
        pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        times = []
        st.reset_dbg(garbage=os.environ.get("ATTN_ZERO_ARENA") != "1")
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                torch.zeros(tuple(self.mdbg.shape), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            ),
            self.mdbg,
        )
        for it in range(iters):
            t0 = time.time()
            ttnn.generic_op([src, self.attn], pd)
            ttnn.synchronize_device(self.dev)
            times.append(time.time() - t0)
        md = ttnn.to_torch(self.mdbg).to(torch.int64).reshape(len(self.col), 32) & 0xFFFFFFFF
        midx = [i for i, c in enumerate(self.col) if any((c.x, c.y) == (m.x, m.y) for m in self.m)]
        md = md[midx]
        sent, done = md[:, 1].max().item(), md[:, 2].max().item()
        lat_us = ((done - sent) & 0xFFFFFFFF) / AICLK_MHZ
        cd = st.read_dbg()
        return lat_us, times, cd, sent

    def phase_detail(self, cd, sent):
        names = dict(
            start=0,
            hin=1,
            c_h0=16,
            c_h1=17,
            hout=2,
            hmc=7,
            q=3,
            qrd=13,
            c_q=18,
            c_qk=19,
            c_exp=20,
            c_pv=21,
            c_fin=22,
            part=4,
            rin=5,
            c_rtil=23,
            c_rend=24,
            rfirst=11,
            rsent=12,
            rout=6,
            rstart=8,
            kv=9,
            r_patch=25,
            r_flush=26,
            rend=10,
        )
        lines = []
        for k, w in names.items():
            v = cd[:, w]
            m = (v != 0).nonzero().flatten()
            if len(m) == 0:
                continue
            r = ((v[m] - sent) & 0xFFFFFFFF).double()
            r = torch.where(r > 2**31, r - 2**32, r) / AICLK_MHZ
            i = int(r.argmax())
            c = self.st.cores[int(m[i])]
            lines.append(
                f"{k}: n={len(m)} min={r.min():.1f} med={r.median():.1f} max={r.max():.1f} @({c.x},{c.y})#{int(m[i])}"
            )
        od = ttnn.to_torch(self.st.out_dbg).reshape(len(self.st.out_cores), -1).to(torch.int64) & 0xFFFFFFFF
        for k, w in dict(o_in=0, o_mc=1, o_done=2).items():
            r = ((od[:, w] - sent) & 0xFFFFFFFF).double()
            r = torch.where(r > 2**31, r - 2**32, r) / AICLK_MHZ
            lines.append(f"{k}: " + " ".join(f"{x:.1f}" for x in r.tolist()))
        return lines

    def grid(self, cd, sent):
        """Per chunk core: reader end / partials done (us after sent) and chunk count, laid out x by y."""
        cells = {}
        for i, c in enumerate(self.st.cores):
            v = []
            for w in (10, 4):
                if cd[i, w] == 0:
                    v.append(None)
                    continue
                r = (int(cd[i, w]) - sent) & 0xFFFFFFFF
                r = r - 2**32 if r > 2**31 else r
                v.append(r / AICLK_MHZ)
            cells[(c.x, c.y)] = (v, int(cd[i, 27]))
        xs = sorted({x for x, _ in cells})
        ys = sorted({y for _, y in cells})
        f = lambda v: "   -" if v is None else f"{v:4.0f}"
        lines = ["grid: reader end/partials done us, chunks; columns x=" + ",".join(map(str, xs))]
        for y in ys:
            row = []
            for x in xs:
                if (x, y) in cells:
                    (re, pd), n = cells[(x, y)]
                    row.append(f"{f(re)}/{f(pd)}:{n:2d}")
                else:
                    row.append(" " * 13)
            lines.append(f"y={y}: " + " ".join(row))
        return lines

    def phases(self, cd, sent):
        """Per-phase latest timestamps relative to `sent` (us)."""
        rel = lambda w: ((cd[:, w] - sent) & 0xFFFFFFFF).float()
        names = dict(hin=1, hout=2, q=3, part=4, rin=5, rout=6, kv=9, rend=10)
        out = {}
        for k, w in names.items():
            v = cd[:, w]
            m = v != 0
            if m.any():
                r = rel(w)[m]
                r = torch.where(r > 2**31, r - 2**32, r)
                out[k] = round(r.max().item() / AICLK_MHZ, 1)
        return out


def bfp8_decode(u8):
    """One bfp8_b 32x32 tile (1088 bytes) -> [32, 32] float."""
    u8 = u8.to(torch.int64)
    e = u8[:64].reshape(4, 16, 1)
    m = u8[64:1088].reshape(4, 16, 16)
    v = (m & 0x7F).double() * torch.pow(2.0, (e - 127 - 6).double())
    v = torch.where((m & 0x80) != 0, -v, v).float()
    t = torch.zeros(32, 32)
    t[:16, :16], t[:16, 16:], t[16:, :16], t[16:, 16:] = v[0], v[1], v[2], v[3]
    return t


def dump(H, full, raw, qf, new_k, new_v, rows):
    st = H.st
    q, k, v, red = st.roles(full)
    hd = st.geom(full)["hd"]
    hin = st.shard(OFF_HIN, 1024, q[0]).view(torch.bfloat16).float()
    log("dump h_in q0 tile0 maxdiff", (unface(hin) - raw["q"][:, :32].bfloat16().float()).abs().max().item())
    qr = st.shard(OFF_QROWS, 32768, q[0]).view(torch.bfloat16).float().reshape(32, 512)
    for b in rows[:2]:
        log(
            f"dump q_rows b={b}",
            qr[b, :6].tolist(),
            "exp",
            qf[b][0, :6].tolist(),
            "maxdiff",
            (qr[b, :hd] - qf[b][0]).abs().max().item(),
        )
    kv = st.shard(OFF_KVP, 34816, k[0])
    kt = bfp8_decode(kv[:1088])
    vv = st.shard(OFF_KVP, 34816, v[0])
    vt = bfp8_decode(vv[16 * 1088 : 17 * 1088])
    for b in rows[:2]:
        log(f"dump K b={b}", kt[b, :6].tolist(), "exp", new_k[b][0, :6].tolist())
        log(f"dump V b={b}", vt[b, :6].tolist(), "exp", new_v[b][0, :6].tolist())
    log("dump K raw exps", kv[:16].tolist(), "mant", kv[64:80].tolist())


def make_cache(nblocks, kvh, bs, hd):
    return torch.zeros(nblocks, kvh, bs, hd)


KV_DTYPE = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[os.environ.get("ATTN_KV_DTYPE", "bf16")]
KV_TB = 2048 if KV_DTYPE == ttnn.bfloat16 else 1088  # bytes per cache tile


def to_dev_cache(dev, t):
    return ttnn.from_torch(
        t, dtype=KV_DTYPE, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def run_case(H, li, B, pos, mode, text="window1536", seed=0, iters=1, check=True):
    cfg = H.cfg
    dev = H.dev
    full = cfg.is_full(li)
    hd = cfg.head_dim(li)
    G = cfg.kv_heads(li)
    NQ = 16 // G
    bs = int(os.environ.get("ATTN_BS", "32")) * (4 if full else 1)  # vLLM block size; full layers 4x
    g = torch.Generator().manual_seed(seed)
    ck = H.ck
    qn = ck.get(f"layers.{li}.self_attn.q_norm.weight").float()
    kn = ck.get(f"layers.{li}.self_attn.k_norm.weight").float()
    nw = H.st.norm_weights(qn, kn, full)
    act = [p for p in pos if p >= 0]
    pos = list(pos) + [-1] * (16 - len(pos))
    # raw rows (16 users) and the K/V history of each user
    raw = dict(q=torch.zeros(16, 16 * hd), k=torch.zeros(16, G * hd), v=torch.zeros(16, G * hd))
    hist_k, hist_v = {}, {}
    gold = None
    if mode == "golden":
        d = torch.load(f"{GOLD}/{text}/layer_{li:02d}.pt", map_location="cpu")
        it = d["intermediates"]
        S = it["q_raw"].shape[0]
        assert not act or max(act) < S
        if not full:
            wv = ck.get(f"layers.{li}.self_attn.v_proj.weight").float()
        gold = it["attn_out_pre_oproj"]
        for b in range(B):
            p = pos[b]
            if p < 0:
                continue
            raw["q"][b] = it["q_raw"][p].reshape(-1)
            raw["k"][b] = it["k_raw"][p].reshape(-1)
            if not full:
                raw["v"][b] = (it["input_layernorm"][p] @ wv.T).reshape(-1)
            hist_k[b] = d["k"][:, :p]  # [kvh, p, hd]
            hist_v[b] = d["v"][:, :p]
    else:
        for b in range(B):
            p = pos[b]
            if p < 0:
                continue
            g = torch.Generator().manual_seed(seed * 1000003 + p)  # a user's data depends only on its position
            raw["q"][b] = torch.randn(16 * hd, generator=g) * 2
            raw["k"][b] = torch.randn(G * hd, generator=g) * 2
            raw["v"][b] = torch.randn(G * hd, generator=g) * 2
            lo = max(0, p - 1023) if not full else 0
            hk = torch.zeros(G, p, hd)
            hv = torch.zeros(G, p, hd)
            hk[:, lo:] = torch.randn(G, p - lo, hd, generator=g)
            hv[:, lo:] = torch.randn(G, p - lo, hd, generator=g)
            hist_k[b], hist_v[b] = hk, hv
    # expected new rows
    new_k, new_v, qf = {}, {}, {}
    for b in hist_k:
        p = pos[b]
        q = rms(raw["q"][b].reshape(16, hd)) * qn
        qf[b] = rope(q, cfg, full, p)
        k = raw["k"][b].reshape(G, hd)
        new_k[b] = rope(rms(k) * kn, cfg, full, p)
        new_v[b] = rms(k) if full else rms(raw["v"][b].reshape(G, hd))
    # page tables: shuffled blocks; sliding blocks outside the window -> block 0 (zero, never read)
    nb_user = {b: pos[b] // bs + 1 for b in hist_k}
    need = []
    for b in hist_k:
        lo = 0 if full else max(0, pos[b] - 1023)
        need += [(b, j) for j in range(lo // bs, nb_user[b])]
    perm = torch.randperm(len(need), generator=g) + 1
    nblocks = len(need) + 1
    width = max(nb_user.values()) if nb_user else 1
    width = (width + 15) // 16 * 16
    pt = torch.zeros(32, width, dtype=torch.int32)
    for (b, j), blk in zip(need, perm.tolist()):
        pt[b, j] = blk
    K = make_cache(nblocks, G, bs, hd)
    V = make_cache(nblocks, G, bs, hd)
    for b in hist_k:
        p = pos[b]
        lo = 0 if full else max(0, p - 1023)
        t = torch.arange(lo, p)
        blk = pt[b, t // bs].long()
        K[blk, :, t % bs] = hist_k[b][:, lo:p].permute(1, 0, 2)
        V[blk, :, t % bs] = hist_v[b][:, lo:p].permute(1, 0, 2)
    kc, vc = to_dev_cache(dev, K), to_dev_cache(dev, V)
    Kq = ttnn.to_torch(kc).float()
    Vq = ttnn.to_torch(vc).float()
    kw = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pt_dev = ttnn.from_torch(pt, dtype=ttnn.int32, **kw)
    pos_dev = ttnn.from_torch(torch.tensor(pos + [-1] * 16, dtype=torch.int32), dtype=ttnn.int32, **kw)
    # ATTN_DELAY_US: the M stand-ins wait this long before sending (emulates the QKV matmul, so the H prep and the
    # first K/V reads overlap it as in the fused layer)
    delay = int(float(os.environ.get("ATTN_DELAY_US", "0")) * AICLK_MHZ)
    th = th_for(B)
    lat, times, cd, sent = H.run(full, B, pos, raw, kc, vc, pt_dev, pos_dev, nw, delay=delay, iters=iters, th=th)
    out, _ = H.attn_tiles(16 * hd // 32, th)
    out15, _ = H.attn_tiles(16 * hd // 32, th, core=15)
    assert torch.equal(out, out15), "M cores 0 and 15 got different attention tiles"
    if os.environ.get("ATTN_DETAIL"):
        for line in H.phase_detail(cd, sent):
            log("  ", line)
    if os.environ.get("ATTN_GRID"):
        for line in H.grid(cd, sent):
            log("  ", line)
    if os.environ.get("ATTN_DUMP"):
        dump(H, full, raw, qf, new_k, new_v, sorted(hist_k))
    kv_bytes = sum((pos[b] + 1 - (0 if full else max(0, pos[b] - 1023))) for b in hist_k) * G * hd * 2 * KV_TB / 1024
    res = dict(
        lat_us=round(lat, 1),
        dram_floor_us=round(kv_bytes / 480e3, 1),
        kv_mb=round(kv_bytes / 1e6, 2),
        host_ms=round(min(times) * 1e3, 2),
        phases=H.phases(cd, sent),
        cb_kb=round(H.cb_peak / 1024, 1),
    )
    res["_out"] = out
    if not check:
        return res
    # reference on the dequantized cache, new row in fp32
    ref = torch.zeros(16, 16 * hd)
    for b in hist_k:
        p = pos[b]
        lo = 0 if full else max(0, p - 1023)
        t = torch.arange(lo, p)
        blk = pt[b, t // bs].long()
        ks = torch.cat([Kq[blk, :, t % bs].permute(1, 0, 2), new_k[b][:, None]], dim=1)  # [G, n, hd]
        vs = torch.cat([Vq[blk, :, t % bs].permute(1, 0, 2), new_v[b][:, None]], dim=1)
        for h in range(16):
            s = qf[b][h] @ ks[h // NQ].T
            ref[b, h * hd : (h + 1) * hd] = torch.softmax(s, -1) @ vs[h // NQ]
    rows = sorted(hist_k)
    if not rows:  # no active user: all outputs zero, no KV row written
        res.update(pcc=1.0, gain=1.0, maxerr=0.0, kv_write_relerr=(0.0, 0.0))
        res["inactive_zero"] = bool(out.abs().max().item() == 0)
        res["cache_unchanged"] = bool(
            torch.equal(ttnn.to_torch(kc).float(), Kq) and torch.equal(ttnn.to_torch(vc).float(), Vq)
        )
        for t in (kc, vc, pt_dev, pos_dev):
            ttnn.deallocate(t)
        return res
    o, r = out[rows], ref[rows]
    res.update(pcc=round(pcc(o, r), 6), gain=round(gain(o, r), 4), maxerr=round((o - r).abs().max().item(), 4))
    res["inactive_zero"] = (
        bool(out[[b for b in range(th) if b not in hist_k]].abs().max().item() == 0) if len(rows) < th else True
    )
    if gold is not None:
        gr = torch.stack([gold[pos[b]] for b in rows])
        res.update(pcc_gold=round(pcc(o, gr), 6), gain_gold=round(gain(o, gr), 4))
    # cache write-back of the new rows
    Kn = ttnn.to_torch(kc).float()
    Vn = ttnn.to_torch(vc).float()
    ek = ev = 0.0
    wk, wv, rk, rv = [], [], [], []
    for b in rows:
        p = pos[b]
        blk = pt[b, p // bs].long()
        ek = max(ek, ((Kn[blk, :, p % bs] - new_k[b]).abs().max() / new_k[b].abs().max()).item())
        ev = max(ev, ((Vn[blk, :, p % bs] - new_v[b]).abs().max() / new_v[b].abs().max()).item())
        wk.append(Kn[blk, :, p % bs].reshape(-1))
        wv.append(Vn[blk, :, p % bs].reshape(-1))
        rk.append(new_k[b].reshape(-1))
        rv.append(new_v[b].reshape(-1))
        # the rest of the tile row's block must be unchanged
        other = torch.ones(bs, dtype=torch.bool)
        other[p % bs] = False
        assert torch.equal(Kn[blk][:, other], Kq[blk][:, other]), "cache rows other than pos changed"
    res.update(kv_write_relerr=(round(ek, 4), round(ev, 4)))
    # bias of the bfp8 rows written by the stage vs the fp32 values (and the host round-to-nearest bfp8 for scale):
    # (projection gain, mean |w| / mean |ref|) for K and V
    wk, wv, rk, rv = (torch.cat(x) for x in (wk, wv, rk, rv))
    res.update(kv_write_gain=(round(gain(wk, rk), 5), round(gain(wv, rv), 5)))
    res.update(
        kv_write_absratio=(
            round((wk.abs().mean() / rk.abs().mean()).item(), 5),
            round((wv.abs().mean() / rv.abs().mean()).item(), 5),
        )
    )
    if os.environ.get("ATTN_KV_HOSTREF"):

        def host_bfp8(x):
            n = x.numel()
            t = x.reshape(-1, 32)
            t = torch.nn.functional.pad(t, (0, 0, 0, (-t.shape[0]) % 32))
            q = ttnn.to_torch(ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()
            return q.reshape(-1)[:n]

        hk, hv = host_bfp8(rk), host_bfp8(rv)
        res.update(kv_host_gain=(round(gain(hk, rk), 5), round(gain(hv, rv), 5)))
        res.update(
            kv_host_absratio=(
                round((hk.abs().mean() / rk.abs().mean()).item(), 5),
                round((hv.abs().mean() / rv.abs().mean()).item(), 5),
            )
        )
    for t in (kc, vc, pt_dev, pos_dev):
        ttnn.deallocate(t)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 5])
    ap.add_argument("--cases", default="short", help="short | long | bench | all | smoke")
    ap.add_argument("--max-pos", type=int, default=40960)
    ap.add_argument("--bench-pos", type=int, nargs="+", default=[32767], help="b1perf: B=1 positions")
    args = ap.parse_args()
    if os.environ.get("ATTN_PYSTACK_S"):  # print the Python stacks of a hang before the watchdog kills the job
        import faulthandler

        faulthandler.dump_traceback_later(int(os.environ["ATTN_PYSTACK_S"]), repeat=True)
    torch.manual_seed(0)
    cfg = Gemma4Config.from_snapshot()
    dev = ttnn.open_device(device_id=0, **device_kwargs())
    ok = True
    try:
        H = Harness(dev, cfg, args.max_pos)
        log("harness ready; chunk cores", H.st.N)
        cases = []
        b16 = [0, 1, 31, 32, 33, 100, 511, 1000, 1023, 1024, 1025, 1200, 1400, 1500, 1534, 1535]
        inactive = [
            ("golden", 1, [-1]),
            ("golden", 4, [-1, -1, -1, -1]),
            ("golden", 16, [-1] * 16),
            ("golden", 4, [-1, 300, -1, 1200]),
            ("random", 4, [-1, 3000, -1, 77]),
        ]
        if args.cases == "inactive":
            cases = list(inactive)
        if args.cases.startswith("inactive:"):  # inactive:i,j,... picks cases of the list
            cases = [inactive[int(i)] for i in args.cases.split(":")[1].split(",")]
        if args.cases == "s16":
            cases = [("golden", 16, b16)]
        if args.cases == "smoke":
            cases = [("golden", 1, [5]), ("golden", 1, [200])]
        if args.cases in ("short", "all"):
            cases += [
                ("golden", 1, [0]),
                ("golden", 1, [5]),
                ("golden", 1, [600]),
                ("golden", 1, [1535]),
                ("golden", 16, b16),
                ("golden", 5, [7, -1, 1300, 64, 1100]),
            ] + inactive
        if args.cases == "b16long":  # full layers only (sliding is window-bound)
            cases += [("random", 16, [32767 - 37 * i for i in range(16)])]
        if args.cases in ("long", "all"):
            cases += [("random", 1, [32767]), ("random", 16, [4096 + 37 * i for i in range(16)])]
        for li in args.layers:
            for mode, B, pos in cases:
                log(f"layer {li} {mode} B={B} pos={pos[:4]}{'...' if len(pos) > 4 else ''}")
                r = run_case(H, li, B, pos, mode)
                good = (
                    r["pcc"] > 0.999
                    and abs(r["gain"] - 1) < 0.01
                    and r["inactive_zero"]
                    and r.get("cache_unchanged", True)
                )
                good = good and max(r["kv_write_relerr"]) < 0.05
                # outputs only after the H stage finished (the M cores' buffer is in use before)
                good = good and r["phases"]["rout"] > r["phases"]["hout"]
                if "pcc_gold" in r:
                    good = good and r["pcc_gold"] > 0.995
                ok &= good
                r.pop("_out", None)
                log(("PASS" if good else "FAIL"), r)
        if args.cases in ("invariance", "all"):
            # batch invariance: a user's output is bitwise the same alone and with 1, 4 and 15 other active users
            for li in args.layers:
                for P in [3000, 20000] if cfg.is_full(li) else [3000]:
                    others = [
                        5,
                        30000 if cfg.is_full(li) else 1500,
                        64,
                        1100,
                        7000,
                        33,
                        2047,
                        400,
                        9000,
                        1,
                        700,
                        4096,
                        260,
                        1535,
                        12,
                    ]
                    runs = [
                        (1, [P], 0),
                        (2, [others[0], P], 1),
                        (5, [others[1], others[2], P, others[3], others[4]], 2),
                        (16, others[5:12] + [P] + others[12:15] + others[0:5], 7),
                    ]
                    base = None
                    for B, pos, slot in runs:
                        r = run_case(H, li, B, pos, "random", check=False)
                        o = r.pop("_out")[slot]
                        if base is None:
                            base = o
                        same = torch.equal(o, base)
                        nd = int((o != base).sum().item())
                        ok &= same
                        log(
                            ("PASS" if same else "FAIL"),
                            f"invariance layer {li} P={P} B={B} slot {slot}: bitwise {same} ({nd} differ, max {(o - base).abs().max().item():.3g}) lat {r['lat_us']} {r['phases']}",
                        )
        if args.cases == "b1perf":
            for li in args.layers:
                for p in args.bench_pos:
                    r = run_case(H, li, 1, [p], "random", iters=5, check=False)
                    r.pop("_out", None)
                    log(f"BENCH layer {li} B=1 pos={p}: {r}")
        if args.cases == "b16perf":
            for li in args.layers:
                bl = [(16, [4095] * 16)] + ([(16, [32767] * 16)] if cfg.is_full(li) else [])
                for B, pos in bl:
                    r = run_case(H, li, B, pos, "random", iters=3, check=False)
                    r.pop("_out", None)
                    log(f"BENCH layer {li} B={B} pos={pos[0]}: {r}")
        if args.cases in ("bench", "all"):
            for li in args.layers:
                bl = [(1, [4095]), (1, [32767]), (16, [4095] * 16), (16, [4096 + 37 * i for i in range(16)])]
                if cfg.is_full(li) and os.environ.get("ATTN_BENCH_B16_32K"):
                    bl.append((16, [32767] * 16))
                for B, pos in bl:
                    r = run_case(H, li, B, pos, "random", iters=5, check=False)
                    r.pop("_out", None)
                    log(f"BENCH layer {li} B={B} pos={pos[0]}: {r}")
    finally:
        ttnn.close_device(dev)
    log("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
