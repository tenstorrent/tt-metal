#!/usr/bin/env python3
"""t1511: CPU emulation of the dense ring SDPA streaming softmax, exact (today) against lazy rescale.

Usage:
  emul1511.py <dump dir> [--devices 0,3] [--qchunks N] [--out table.md]
              [--exp math|fast] [--round nearest|trunc] [--mm-acc tile|chunk] [--folders a,b] [--thr-octaves 16]

<dump dir> is one dump folder (holds meta.json) or a folder of them (f<forward>_b<block>/), as written by
drive_flash1511.py: {q,k,v,out}_r<tp>c<sp>.pt (bf16, [1, heads, rows, dim], one file a ring device) + meta.json.

What is emulated (file:line of the kernel, tree 59c3debd2a7d):
- K order seen by a Q device: its own K first, then the ring neighbours alternately +1, -1, +2, -2, ...
  (kernels/ring_id_sequencer.hpp:44-80, ring_joint_sdpa_program_factory.cpp:312-328); in a ring device the K chunks
  in local order (compute_streaming.hpp:2417). K rows at or after logical_n never count: whole chunks are skipped
  (compute_streaming.hpp:2242-2274), the chunk on the boundary is narrowed and its last tile masked with -inf
  (2475-2523, 1144-1183).
- Chunk sizes: program_config q_chunk_size / k_chunk_size are rows; the kernel works in tiles of 32
  (ring_joint_sdpa_program_factory.cpp:1632-1633).
- Formats: the streaming path runs only with fp32_dest_acc_en=false (factory:1904); then Q@K^T, max, sum, out,
  alpha and the staging buffers are all bf16 (factory:2515-2532, 2599-2634). Here: float32 math, rounded to bf16
  wherever the kernel packs or holds a value in the 16-bit DEST.
- exact step (compute_streaming.hpp:905-1641): s = bf16(Q@K^T); m_new = max(m, rowmax(s));
  p = bf16(exp(bf16(s - m_new) * scale)); sum tile (32 columns a row) += p, one K tile at a time (:403-421);
  out_cur = bf16(p@V); alpha = bf16(exp(bf16(m - m_new) * scale_bf16)) (:436-469, scale truncated to bf16);
  out = bf16(out_cur + bf16(alpha * out)); sum = bf16(sum_cur + bf16(alpha * sum))
  (sdpa_streaming_common.hpp:293-366). End: out * bf16(1 / bf16(rowsum(sum tile))) (:431-541).
- lazy step (design of NOTES.md, rule of sparse_ring_streaming.hpp:624-626, 764): growth = max over the rows of the
  Q chunk (one head) of bf16(m_new - m). growth <= thr (16 ln2 / scale, upper 16 bits): keep m, p = 2^-28 exp(...),
  out and sum accumulate with no rescale. growth > thr ("redo"): the exact step (with the 2^-28 factor), m = m_new.
- --exp fast: the Phase 1 exp of the kernel (exp_packthread_tile_init<true, scale, InputClamping::None>,
  ckernel_sfpu_exp.h:869-879, 946-976): bits = int16(x * 256/ln2 * scale + 32500.818) << 15, negative -> 0 (ReLU);
  lazy lowers the constant by 256 * 28. --exp math (default): exact exp, 2^-28 as a multiply.
Not modelled: HiFi2 multiplier precision, the order of adds inside one tile matmul, the device's rounding mode
(nearest even here; --round trunc is far from the device output). The emulation is a statistical model of the
bf16 errors, not bit-exact: see the "exact vs device out" row.
Defaults: 2 Q devices (first, middle), 6 Q chunks a device, evenly spaced (all 38 of a 10 s dump would take about
2 minutes a folder); --qchunks 0 takes every Q chunk. About 35 s a folder on 4 threads.
"""
import argparse
import json
import math
import os
import struct
import sys
import time

import torch
import torch.nn.functional as F

TILE = 32
LN2 = 0.6931471805599453
EXP_OCTAVES = 28  # sparse_ring_streaming.hpp:881
FAST_A = 256.0 * 1.4426950408889634  # ckernel_sfpu_exp.h:956-957
FAST_C = 32500.818359375  # ckernel_sfpu_exp.h:958
PAIRS = [
    ("lazy vs exact", "lazy", "exact"),
    ("exact vs float64", "exact", "f64"),
    ("lazy vs float64", "lazy", "f64"),
    ("exact vs device out", "exact", "dev"),
    ("lazy vs device out", "lazy", "dev"),
    ("device out vs float64", "dev", "f64"),
]


# ---------------------------------------------------------------- bf16 helpers
def bf16_nearest(x):
    """float32 -> bf16 (round to nearest even, torch's cast) -> float32."""
    return x.to(torch.bfloat16).to(torch.float32)


def bf16_trunc(x):
    """float32 -> upper 16 bits kept -> float32."""
    return (x.contiguous().view(torch.int32) & -65536).view(torch.float32)


def f32(v):
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def f32_upper16(v):
    """Value of a float32 with its low 16 bits cleared (uint16(bits >> 16) read as bf16)."""
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0] & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


# ---------------------------------------------------------------- ring order
def ring_order(idx, size, topology="ring"):
    """ring_id_sequencer.hpp ported: the order in which device idx processes the K of the ring devices."""
    if topology == "linear":
        expected = [size - 1 - idx, idx]  # [+ side, - side]
    else:
        fwd = size // 2
        expected = [size - 1 - fwd, fwd]
    received = [0, 0]
    cur = 0
    order = []
    for t in range(size):
        if t == 0:
            order.append(idx)
            if expected[cur] == 0:
                cur = 1 - cur
            continue
        received[cur] += 1
        if cur == 1:
            order.append((idx - received[cur] + size) % size)
        else:
            order.append((idx + received[cur]) % size)
        nxt = 1 - cur
        if received[nxt] < expected[nxt]:
            cur = nxt
    return order


def k_steps(order, rows, k_chunk, logical_n):
    """(ring_iter, ring device, row start in the device, valid rows) of each K chunk the kernel processes."""
    steps = []
    for it, dev in enumerate(order):
        for a in range(0, rows, k_chunk):
            g = dev * rows + a
            n = min(k_chunk, rows - a, logical_n - g)
            if n > 0:
                steps.append((it, dev, a, n))
    return steps


# ---------------------------------------------------------------- statistics
class Pair:
    def __init__(self):
        self.n = 0
        self.sabs = 0.0
        self.mabs = 0.0
        self.sref = 0.0
        self.sa = self.sb = self.saa = self.sbb = self.sab = 0.0

    def add(self, a, b):
        a = a.double().reshape(-1)
        b = b.double().reshape(-1)
        d = (a - b).abs()
        self.n += a.numel()
        self.sabs += d.sum().item()
        self.mabs = max(self.mabs, d.max().item())
        self.sref += b.abs().sum().item()
        self.sa += a.sum().item()
        self.sb += b.sum().item()
        self.saa += (a * a).sum().item()
        self.sbb += (b * b).sum().item()
        self.sab += (a * b).sum().item()

    def merge(self, o):
        self.mabs = max(self.mabs, o.mabs)
        for f in ("n", "sabs", "sref", "sa", "sb", "saa", "sbb", "sab"):
            setattr(self, f, getattr(self, f) + getattr(o, f))

    def result(self):
        if self.n == 0:
            return None
        n = self.n
        ref = self.sref / n
        cov = self.sab - self.sa * self.sb / n
        va = self.saa - self.sa * self.sa / n
        vb = self.sbb - self.sb * self.sb / n
        pcc = cov / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")
        return {
            "n": n,
            "max_abs": self.mabs,
            "mean_abs": self.sabs / n,
            "ref_mean_abs": ref,
            "rel_max": self.mabs / ref if ref > 0 else float("nan"),
            "rel_mean": self.sabs / n / ref if ref > 0 else float("nan"),
            "pcc": pcc,
        }


class Redo:
    def __init__(self, n_steps_max=0, ring=0):
        self.steps = 0
        self.redo = 0
        self.over28 = 0
        self.rows = 0
        self.rows_over = 0
        self.max_growth_x_scale = 0.0
        self.by_ring = [0] * ring
        self.steps_by_ring = [0] * ring
        self.by_step = [0] * n_steps_max
        self.steps_by_step = [0] * n_steps_max

    def merge(self, o):
        for f in ("steps", "redo", "over28", "rows", "rows_over"):
            setattr(self, f, getattr(self, f) + getattr(o, f))
        self.max_growth_x_scale = max(self.max_growth_x_scale, o.max_growth_x_scale)
        for f in ("by_ring", "steps_by_ring", "by_step", "steps_by_step"):
            a, b = getattr(self, f), getattr(o, f)
            if len(a) < len(b):
                a.extend([0] * (len(b) - len(a)))
            for i, x in enumerate(b):
                a[i] += x

    def log2_bins(self):
        bins = {}
        for i in range(1, len(self.by_step)):
            lo = 1 << (i.bit_length() - 1)
            key = f"{lo}-{min(2 * lo - 1, len(self.by_step) - 1)}"
            r, s = bins.get(key, (0, 0))
            bins[key] = (r + self.by_step[i], s + self.steps_by_step[i])
        return bins

    def result(self):
        s = max(self.steps, 1)
        return {
            "steps_after_first": self.steps,
            "redo_steps": self.redo,
            "redo_share": self.redo / s,
            "over_28ln2_steps": self.over28,
            "over_28ln2_share": self.over28 / s,
            "single_rows_over_thr_share": self.rows_over / max(self.rows, 1),
            "max_growth_x_scale": self.max_growth_x_scale,
            "redo_by_ring_iteration": self.by_ring,
            "steps_by_ring_iteration": self.steps_by_ring,
            "redo_by_k_step_log2_bins": {k: {"redo": r, "steps": n} for k, (r, n) in self.log2_bins().items()},
            "redo_by_k_step": self.by_step,
        }


# ---------------------------------------------------------------- the kernel's streaming softmax
class Emu:
    """One accumulator state (exact or lazy) over a batch [heads, q chunks, q rows]."""

    def __init__(self, cfg, lazy, redo=None):
        self.cfg = cfg
        self.lazy = lazy
        self.redo = redo
        self.R = bf16_nearest if cfg["round"] == "nearest" else bf16_trunc
        self.m = None
        self.out = None
        self.sum = None

    def exp_p(self, d):
        c = self.cfg
        if c["exp"] == "fast":
            const = FAST_C - (256.0 * EXP_OCTAVES if self.lazy else 0.0)
            i = torch.round(d * c["fast_a_scaled"] + const).clamp_(0, 32767).to(torch.int32)
            return (i << 15).view(torch.float32)  # negative results are zeroed by the pack ReLU
        p = torch.exp(d * c["scale"])
        if self.lazy:
            p = p * (2.0**-EXP_OCTAVES)
        return p

    def matmul(self, a, b):
        """a [H, nq, R, n] @ b [H, 1, n, D], rounded as the 16-bit DEST accumulator does."""
        R = self.R
        if self.cfg["mm_acc"] == "chunk":
            return R(a @ b)
        n = a.shape[-1]
        acc = None
        for t in range(0, n, TILE):
            part = a[..., t : t + TILE] @ b[..., t : t + TILE, :]
            acc = R(part) if acc is None else R(acc + part)
        return acc

    def sum_tile(self, p):
        n = p.shape[-1]
        nt = (n + TILE - 1) // TILE
        if n % TILE:
            p = F.pad(p, (0, nt * TILE - n))
        pt = p.reshape(*p.shape[:-1], nt, TILE)
        acc = pt[..., 0, :]
        for t in range(1, nt):
            acc = self.R(acc + pt[..., t, :])
        return acc

    def step(self, s, rowmax, vc, step_idx, ring_iter):
        """s [H, nq, R, n] (bf16 values), rowmax [H, nq, R, 1], vc [H, 1, n, D]."""
        R, c = self.R, self.cfg
        first = self.m is None
        if first:
            m_use = rowmax
        else:
            m_new = torch.maximum(self.m, rowmax)
            if self.lazy:
                growth = R(m_new - self.m)  # [H, nq, R, 1]
                g = growth.amax(dim=(-2, -1))  # [H, nq]: the Q-chunk-wide flag
                redo = g > c["thr"]
                if self.redo is not None:
                    r = self.redo
                    r.steps += g.numel()
                    r.redo += int(redo.sum())
                    r.over28 += int((g > c["thr28"]).sum())
                    r.rows += growth.numel()
                    r.rows_over += int((growth > c["thr"]).sum())
                    r.max_growth_x_scale = max(r.max_growth_x_scale, float(g.max()) * c["scale"])
                    r.by_ring[ring_iter] += int(redo.sum())
                    r.steps_by_ring[ring_iter] += g.numel()
                    r.by_step[step_idx] += int(redo.sum())
                    r.steps_by_step[step_idx] += g.numel()
                m_use = torch.where(redo[..., None, None], m_new, self.m)
            else:
                m_use = m_new
        p = R(self.exp_p(R(s - m_use)))
        sum_cur = self.sum_tile(p)
        out_cur = self.matmul(p, vc)
        if first:
            self.out, self.sum = out_cur, sum_cur
        else:
            # alpha is exactly 1 where the max is kept (every lazy step): plain accumulation
            alpha = R(torch.exp(R(self.m - m_use) * c["scale_alpha"]))
            self.out = R(out_cur + R(alpha * self.out))
            self.sum = R(sum_cur + R(alpha * self.sum))
        self.m = m_use

    def result(self):
        R = self.R
        total = R(self.sum.sum(-1, keepdim=True))
        return R(self.out * R(1.0 / total))


def emulate_device(q, k_all, v_all, steps, cfg, redo, progress=None):
    """q [H, nq, Rq, D]; k_all, v_all [H, ring, rows, D]. Returns exact and lazy outputs [H, nq, Rq, D]."""
    exact = Emu(cfg, lazy=False)
    lazy = Emu(cfg, lazy=True, redo=redo)
    t0 = time.time()
    # many small ops: one thread is faster here than four (the float64 reference uses the four)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for i, (it, dev, a, n) in enumerate(steps):
        kc = k_all[:, dev, a : a + n].unsqueeze(1)  # [H, 1, n, D]
        vc = v_all[:, dev, a : a + n].unsqueeze(1)
        # Q@K^T: [H, nq, Rq, D] @ [H, 1, D, n]; with --mm-acc tile the 4 inner tiles round one by one
        kt = kc.transpose(-1, -2)
        if cfg["mm_acc"] == "chunk":
            s = exact.R(q @ kt)
        else:
            s = None
            for t in range(0, q.shape[-1], TILE):
                part = q[..., t : t + TILE] @ kt[..., t : t + TILE, :]
                s = exact.R(part) if s is None else exact.R(s + part)
        rowmax = s.amax(-1, keepdim=True)
        exact.step(s, rowmax, vc, i, it)
        lazy.step(s, rowmax, vc, i, it)
        if progress and (i + 1) % 40 == 0:
            print(f"    {progress}: K step {i + 1}/{len(steps)}, {time.time() - t0:.1f} s", flush=True)
    torch.set_num_threads(threads)
    return exact.result(), lazy.result()


def reference_f64(q, k_valid, v_valid, scale, rows_at_once=1024):
    """softmax(Q K^T * scale) @ V in float64, no chunking of K. q [H, nq, Rq, D]; k_valid, v_valid [H, N, D]."""
    H, nq, Rq, D = q.shape
    out = torch.empty(H, nq * Rq, v_valid.shape[-1], dtype=torch.float64)
    for h in range(H):
        qh = q[h].reshape(nq * Rq, D).double()
        kt = k_valid[h].double().t().contiguous()
        vh = v_valid[h].double()
        for a in range(0, qh.shape[0], rows_at_once):
            sc = (qh[a : a + rows_at_once] @ kt) * scale
            sc -= sc.amax(-1, keepdim=True)
            sc.exp_()
            sc /= sc.sum(-1, keepdim=True)
            out[h, a : a + rows_at_once] = sc @ vh
            del sc
    return out.reshape(H, nq, Rq, -1)


# ---------------------------------------------------------------- dump reading
def read_meta(folder):
    with open(os.path.join(folder, "meta.json")) as f:
        m = json.load(f)
    notes = []
    sp_axis = int(m.get("sp_mesh_axis", 1))
    ring = int(m["mesh_shape"][sp_axis])
    rows = int(m["per_device_rows"])
    files = {}
    for tag in ("q", "k", "v", "out"):
        fl = m["tensors"][tag]["files"]
        tp0 = min(x["tp_index"] for x in fl)
        by_sp = {int(x["sp_index"]): x["file"] for x in fl if x["tp_index"] == tp0}
        files[tag] = [by_sp[j] for j in range(ring)]
    am = m.get("attention_module") or {}
    dim = int(am.get("head_dim") or m["tensors"]["q"]["saved_shape"][-1])
    scale = m.get("scale")
    if not isinstance(scale, (int, float)):
        scale = am.get("sdpa_scale")
        if not isinstance(scale, (int, float)):
            scale = 1.0 / math.sqrt(dim)
            notes.append("scale not in meta: 1/sqrt(head_dim)")
    ln = m.get("logical_n")
    if not isinstance(ln, int):
        ln = rows * ring
        notes.append("logical_n not in meta: padded_n used (no K masked)")
    pc = m.get("program_config") or {}
    qc, kc = pc.get("q_chunk_size"), pc.get("k_chunk_size")
    if not isinstance(qc, int) or not isinstance(kc, int):
        raise SystemExit(f"{folder}: no q_chunk_size / k_chunk_size in meta program_config")
    topo = str((m.get("kwargs") or {}).get("topology", "Ring"))
    ckc = m.get("compute_kernel_config") or {}
    if ckc.get("fp32_dest_acc_en") is True:
        notes.append("fp32_dest_acc_en is true: the kernel did not run the bf16 streaming path emulated here")
    return {
        "ring": ring,
        "rows": rows,
        "files": files,
        "dim": dim,
        "scale": f32(scale),
        "logical_n": ln,
        "q_chunk": qc,
        "k_chunk": kc,
        "topology": "linear" if "linear" in topo.lower() else "ring",
        "notes": notes,
        "clip": m.get("clip"),
    }


def load(folder, name):
    t = torch.load(os.path.join(folder, name), map_location="cpu", weights_only=True)
    return t.float().reshape(-1, t.shape[-2], t.shape[-1])  # [heads, rows, dim]


def pick_chunks(n_chunks, want):
    if want <= 0 or want >= n_chunks:
        return list(range(n_chunks))
    if want == 1:
        return [n_chunks // 2]
    return sorted({round(i * (n_chunks - 1) / (want - 1)) for i in range(want)})


def run_folder(folder, args):
    meta = read_meta(folder)
    ring, rows, ln = meta["ring"], meta["rows"], meta["logical_n"]
    scale = meta["scale"]
    thr_raw = f32(f32(args.thr_octaves * LN2) / scale)
    cfg = {
        "scale": scale,
        "scale_alpha": f32_upper16(scale),  # compute_streaming.hpp:439
        "fast_a_scaled": f32(f32(FAST_A) * scale),
        "thr": f32_upper16(thr_raw),  # sparse_ring_streaming.hpp:624-626
        "thr28": 28.0 * LN2 / scale,
        "exp": args.exp,
        "round": args.round,
        "mm_acc": args.mm_acc,
    }
    devices = args.devices if args.devices is not None else sorted({0, (ring - 1) // 2})
    devices = [d for d in devices if 0 <= d < ring]
    n_q_chunks = (rows + meta["q_chunk"] - 1) // meta["q_chunk"]
    chunks = pick_chunks(n_q_chunks, args.qchunks)
    print(
        f"{os.path.basename(folder)}: ring {ring} ({meta['topology']}), rows/device {rows}, logical_n {ln}, "
        f"scale {scale:.6g}, q_chunk {meta['q_chunk']}, k_chunk {meta['k_chunk']}, thr {cfg['thr']:.6g} raw "
        f"({cfg['thr'] * scale / LN2:.3f} octaves); Q devices {devices}, Q chunks {chunks} of {n_q_chunks}",
        flush=True,
    )
    for n in meta["notes"]:
        print(f"  note: {n}", flush=True)
    t0 = time.time()
    k_all = torch.stack([load(folder, f) for f in meta["files"]["k"]], dim=1)  # [H, ring, rows, D]
    v_all = torch.stack([load(folder, f) for f in meta["files"]["v"]], dim=1)
    H = k_all.shape[0]
    k_valid = k_all.reshape(H, ring * rows, -1)[:, :ln]
    v_valid = v_all.reshape(H, ring * rows, -1)[:, :ln]
    pairs = {name: Pair() for name, _, _ in PAIRS}
    n_steps_max = ring * ((rows + meta["k_chunk"] - 1) // meta["k_chunk"])
    redo = Redo(n_steps_max, ring)
    orders = {}
    for dev in devices:
        q_dev = load(folder, meta["files"]["q"][dev])
        o_dev = load(folder, meta["files"]["out"][dev])
        Rq = meta["q_chunk"]

        def cut(x):  # the sampled Q chunks [H, nq, Rq, D]; a short last chunk is padded with zero rows
            parts = [x[:, c * Rq : (c + 1) * Rq] for c in chunks]
            return torch.stack([F.pad(t, (0, 0, 0, Rq - t.shape[1])) for t in parts], dim=1).contiguous()

        q = cut(q_dev)
        dev_out = cut(o_dev)
        order = ring_order(dev, ring, meta["topology"])
        orders[dev] = order
        steps = k_steps(order, rows, meta["k_chunk"], ln)
        ex, lz = emulate_device(q, k_all, v_all, steps, cfg, redo, progress=f"device {dev}")
        t1 = time.time()
        ref = reference_f64(q, k_valid, v_valid, scale)
        outs = {"exact": ex, "lazy": lz, "f64": ref, "dev": dev_out}
        # Q rows at or after logical_n are pad: not compared
        lrow = torch.tensor([c * Rq for c in chunks])[:, None] + torch.arange(Rq)[None, :]
        valid = ((lrow < rows) & (dev * rows + lrow < ln))[None].expand(H, -1, -1)
        for name, a, b in PAIRS:
            pairs[name].add(outs[a][valid], outs[b][valid])
        print(
            f"  device {dev}: K order {order}, {len(steps)} K steps, emulation {t1 - t0:.1f} s, "
            f"float64 {time.time() - t1:.1f} s",
            flush=True,
        )
        t0 = time.time()
    info = {
        "folder": folder,
        "clip": meta["clip"],
        "ring": ring,
        "topology": meta["topology"],
        "rows_per_device": rows,
        "logical_n": ln,
        "scale": scale,
        "q_chunk_size": meta["q_chunk"],
        "k_chunk_size": meta["k_chunk"],
        "thr_raw_bf16": cfg["thr"],
        "heads": H,
        "q_devices": devices,
        "k_order": {str(d): o for d, o in orders.items()},
        "q_chunks_sampled": chunks,
        "q_chunks_per_device": n_q_chunks,
        "notes": meta["notes"],
    }
    return info, pairs, redo


# ---------------------------------------------------------------- report
def fmt(x):
    return "n/a" if x is None or x != x else f"{x:.3g}"


def pair_table(pairs):
    lines = [
        "| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |",
        "|---|---|---|---|---|---|",
    ]
    for name, _, _ in PAIRS:
        r = pairs[name].result()
        if r is None:
            continue
        lines.append(
            f"| {name} | {fmt(r['max_abs'])} | {fmt(r['mean_abs'])} | {fmt(r['rel_max'])} | {fmt(r['rel_mean'])} "
            f"| {fmt(1.0 - r['pcc'])} |"
        )
    return lines


def redo_lines(redo):
    r = redo.result()
    lines = [
        f"- (head, Q chunk, K chunk) steps after the first: {r['steps_after_first']}; redo (growth > thr): "
        f"{r['redo_steps']} ({100 * r['redo_share']:.3f} %); growth > 28 ln2 / scale: {r['over_28ln2_steps']} "
        f"({100 * r['over_28ln2_share']:.3f} %); single rows over thr: {100 * r['single_rows_over_thr_share']:.4f} %; "
        f"largest growth x scale: {r['max_growth_x_scale']:.2f} (16 ln2 = 11.09, 28 ln2 = 19.41)",
        "- redo / steps by ring iteration (own device first): "
        + ", ".join(f"{a}/{b}" for a, b in zip(r["redo_by_ring_iteration"], r["steps_by_ring_iteration"])),
        "- redo / steps by K step index (bins): "
        + ", ".join(f"[{k}] {v['redo']}/{v['steps']}" for k, v in r["redo_by_k_step_log2_bins"].items()),
    ]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dump_dir")
    ap.add_argument("--devices", type=lambda s: [int(x) for x in s.split(",")], default=None)
    ap.add_argument("--qchunks", type=int, default=6, help="Q chunks sampled a device, evenly spaced; 0 = all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--exp", choices=["math", "fast"], default="math")
    ap.add_argument("--round", choices=["nearest", "trunc"], default="nearest")
    ap.add_argument("--mm-acc", dest="mm_acc", choices=["tile", "chunk"], default="tile")
    ap.add_argument("--folders", type=lambda s: s.split(","), default=None)
    ap.add_argument("--thr-octaves", dest="thr_octaves", type=float, default=16.0)
    args = ap.parse_args(argv)
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.set_flush_denormal(True)  # the device has no denormals

    root = os.path.abspath(args.dump_dir)
    if os.path.isfile(os.path.join(root, "meta.json")):
        folders = [root]
    else:
        names = sorted(
            n for n in os.listdir(root) if not n.endswith(".tmp") and os.path.isfile(os.path.join(root, n, "meta.json"))
        )
        if args.folders:
            names = [n for n in names if n in args.folders]
        folders = [os.path.join(root, n) for n in names]
    if not folders:
        raise SystemExit(f"no dump folder with meta.json under {root}")
    out_md = args.out or os.path.join(root, "numerics.md")
    t_all = time.time()
    all_pairs = {name: Pair() for name, _, _ in PAIRS}
    all_redo = Redo()
    md = [
        "# t1511: dense ring SDPA, exact against lazy rescale (CPU emulation, bf16)",
        "",
        f"dump: {root}; options: exp={args.exp}, round={args.round}, mm-acc={args.mm_acc}, "
        f"thr={args.thr_octaves:g} octaves, qchunks={args.qchunks}, devices={args.devices or 'first + middle'}",
        "",
    ]
    result = {"dump": root, "options": vars(args), "folders": {}}
    for folder in folders:
        info, pairs, redo = run_folder(folder, args)
        key = os.path.basename(folder)
        md += [
            f"## {key}",
            f"scale {info['scale']:.6g}, q_chunk {info['q_chunk_size']}, k_chunk {info['k_chunk_size']}, logical_n "
            f"{info['logical_n']}, heads {info['heads']}, Q devices {info['q_devices']}, Q chunks "
            f"{info['q_chunks_sampled']} of {info['q_chunks_per_device']}",
            "",
        ]
        md += pair_table(pairs) + [""] + redo_lines(redo) + [""]
        result["folders"][key] = {
            "info": info,
            "pairs": {n: p.result() for n, p in pairs.items()},
            "redo": redo.result(),
        }
        for n in all_pairs:
            all_pairs[n].merge(pairs[n])
        all_redo.merge(redo)
        r = pairs["lazy vs exact"].result()
        print(
            f"  lazy vs exact: max abs {fmt(r['max_abs'])}, mean / mean abs ref {fmt(r['rel_mean'])}; redo share "
            f"{100 * redo.result()['redo_share']:.3f} %",
            flush=True,
        )
    md += ["## overall", ""] + pair_table(all_pairs) + [""] + redo_lines(all_redo) + [""]
    result["overall"] = {"pairs": {n: p.result() for n, p in all_pairs.items()}, "redo": all_redo.result()}
    result["seconds"] = time.time() - t_all
    text = "\n".join(md)
    with open(out_md, "w") as f:
        f.write(text + "\n")
    out_json = os.path.splitext(out_md)[0] + ".json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=1)
    print("\n" + "\n".join(md[md.index("## overall") :]))
    print(f"wrote {out_md} and {out_json} in {time.time() - t_all:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
