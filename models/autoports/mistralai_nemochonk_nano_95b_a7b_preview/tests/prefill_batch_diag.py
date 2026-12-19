"""Where batched-row prefill (model.prefill_rows) first leaves the per-row path (test_prefill_batch: logits KL up to
6.7e-3, GDP state max|d| 1.53). test_prefill_batch's rows, both paths, with every mixer and FFN call recorded (chip 0):
per block and row, the mixer input h (the token-wise output the row's mixer sees), the mixer output y (per-chip
partial), the FFN input g and output z, rows 0..T-1 of each row; after the call, the GDP state of each row's slot.
Prints max|d| (and max|d| / max|ref|) per block and quantity, and the first block and quantity past rounding.
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.prefill_batch_diag"""
import sys

import torch

import ttnn

from ..tt import generator as G
from ..tt import glue
from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator
from ..tt.model import prefill_pad

REC = []  # (kind, row or None, h_in, out) bf16 host, chip 0
CUR = {"row": None}


def h0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.bfloat16).reshape(-1, t.shape[-1]).clone()


def hall(t):
    """Every chip's tensor -> [chips, rows, W] bf16 host."""
    return torch.stack([ttnn.to_torch(x).to(torch.bfloat16).reshape(-1, t.shape[-1]) for x in
                        ttnn.get_device_tensors(t)]).clone()


AR = []  # (row or None, input on every chip, output chip 0) per all_reduce call


def hook_ar():
    """model.all_reduce recorded: is the per-chip input already different, or does the all-reduce of identical
    partials differ between the per-row and the batched call (a T-dependent reduction)?"""
    from ..tt import model as M

    ar_f = M.all_reduce

    def ar(t, *a, **k):
        out = ar_f(t, *a, **k)
        if sum(1 for e in AR if e[0] == CUR["row"]) < 12:  # the first blocks only (host RAM)
            AR.append((CUR["row"], hall(t), h0(out)))
        return out

    M.all_reduce = ar


def hook(m):
    gdp_f, mqa_f, moe_f, dense_f, row_f = m.gdp.gdp_prefill, m.mqa.mqa_prefill, m.moe.moe_prefill, \
        glue.DenseFFN.__call__, m.prefill_row

    def mixer(kind, f):
        def call(w, h, state, *a, **k):
            y = f(w, h, state, *a, **k)
            T = a[-1] if a and isinstance(a[-1], int) else h.shape[-2]
            REC.append((kind, CUR["row"], h0(h)[:T], h0(y)[:T]))
            return y
        return call

    def moe(w, g, u, **k):
        z = moe_f(w, g, u, **k)
        REC.append(("moe", CUR["row"], h0(g), h0(z)))
        return z

    def dense(self, g):
        z = dense_f(self, g)
        REC.append(("dense", CUR["row"], h0(g), h0(z)))
        return z

    def row(ids, start, slot, *a, **k):
        CUR["row"] = slot
        try:
            return row_f(ids, start, slot, *a, **k)
        finally:
            CUR["row"] = None

    m.gdp.gdp_prefill = mixer("gdp", gdp_f)
    m.mqa.mqa_prefill = mixer("mqa", mqa_f)
    m.moe.moe_prefill = moe
    glue.DenseFFN.__call__ = dense
    m.prefill_row = row


def stat(a, b):
    """(max |a - b|, that / max |a|, ||a - b|| / ||a||)"""
    a, b = a.float(), b.float()
    if not a.numel():
        return 0.0, 0.0, 0.0
    d = float((a - b).abs().max())
    ref = float(a.abs().max())
    na = float(a.norm())
    return d, d / ref if ref else 0.0, float((a - b).norm()) / na if na else 0.0


def main():
    mesh = open_mesh()
    try:
        with heartbeat("prefill_batch_diag"):
            g = NemoGenerator(mesh, max_batch=16, max_seq_len=65536)
            nb = 96
            g.allocate_caches(nb)
        bs = g.block_size
        gen = torch.Generator().manual_seed(0)
        lens = [21, 127, 300, 1000, 64, 700]
        starts = [0, 0, 0, 0, 0, 300]
        B = len(lens)
        tok = torch.zeros(B, max(lens), dtype=torch.int64)
        for r, n in enumerate(lens):
            tok[r, :n] = torch.randint(1000, 100000, (n,), generator=gen)
        per = [(n + bs - 1) // bs for n in lens]
        base = [sum(per[:r]) for r in range(B)]
        pt = torch.zeros(B, g.W, dtype=torch.int32)
        for r in range(B):
            pt[r, : per[r]] = torch.arange(base[r], base[r] + per[r], dtype=torch.int32)
        slots = list(range(B))
        G.PREFILL_BATCH = False
        g.prefill(tok[5:6], [0], [starts[5]], [5], pt[5:6], [False])
        ttnn.synchronize_device(mesh)
        gst = g.model.caches["gdp"]
        snaps = {k: st.snapshot(5) for k, st in gst.items()}
        hook(g.model)
        hook_ar()
        runs = {}
        ars = {}
        for batched in (False, True):
            G.PREFILL_BATCH = batched
            for k, st in gst.items():
                st.restore(snaps[k], 5)
            REC.clear()
            AR.clear()
            g.prefill(tok, starts, lens, slots, pt, [True] * B)
            ttnn.synchronize_device(mesh)
            states = {k: (ttnn.to_torch(ttnn.get_device_tensors(st.conv)[0]).float(),
                          ttnn.to_torch(ttnn.get_device_tensors(st.rec)[0]).float()) for k, st in gst.items()}
            runs[batched] = (list(REC), states)
            ars[batched] = list(AR)
            print(f"RES {'batched' if batched else 'per-row'}: {len(REC)} calls recorded", flush=True)
        (ra, sa), (rb, sb) = runs[False], runs[True]
        T = [lens[r] - starts[r] for r in range(B)]
        Tp = [prefill_pad(t) for t in T]
        off = [sum(Tp[:r]) for r in range(B)]
        # per-row: calls grouped by row; per row the k-th mixer / ffn call is block k's
        per_row = {r: {"mix": [], "ffn": []} for r in range(B)}
        for kind, row, hi, out in ra:
            per_row[row]["mix" if kind in ("gdp", "mqa") else "ffn"].append((kind, hi, out))
        # batched: mixer calls come per block in row order, ffn calls once per block for all rows
        bmix, bffn = [], []
        for kind, row, hi, out in rb:
            (bmix if kind in ("gdp", "mqa") else bffn).append((kind, hi, out))
        nblk = len(per_row[0]["mix"])
        assert len(bmix) == nblk * B, (len(bmix), nblk, B)
        first = None
        print("RES block kind | mixer in h max|d| (rel) | mixer out y | ffn in g | ffn out z   (max over rows)",
              flush=True)
        for b in range(nblk):
            row_stats = []
            for r in range(B):
                kind, ha, ya = per_row[r]["mix"][b]
                _, hb, yb = bmix[b * B + r]
                row_stats.append((stat(ha, hb), stat(ya, yb)))
            line = f"RES {b:2d} {kind:4s} | h {max(s[0][0] for s in row_stats):.3g} ({max(s[0][1] for s in row_stats):.2g}," \
                   f" norm {max(s[0][2] for s in row_stats):.2g}) | y {max(s[1][0] for s in row_stats):.3g}" \
                   f" ({max(s[1][1] for s in row_stats):.2g}, norm {max(s[1][2] for s in row_stats):.2g})"
            worst = [(f"block {b} {kind} mixer input", row_stats[r][0], r) for r in range(B)] + \
                    [(f"block {b} {kind} mixer output", row_stats[r][1], r) for r in range(B)]
            print(line, flush=True)
            for what, (d, rel, _nrm), r in worst:
                if first is None and rel > 2e-2:
                    first = (what, r, d, rel)
        for k in range(min(len(per_row[0]["ffn"]), len(bffn))):
            kind, gb_, zb_ = bffn[k]
            gs, zs = [], []
            for r in range(B):
                _, ga, za = per_row[r]["ffn"][k]
                gs.append(stat(ga[: T[r]], gb_[off[r]: off[r] + T[r]]))
                zs.append(stat(za[: T[r]], zb_[off[r]: off[r] + T[r]]))
            print(f"RES ffn {k:2d} {kind:5s} | g {max(s[0] for s in gs):.3g} ({max(s[1] for s in gs):.2g}, norm "
                  f"{max(s[2] for s in gs):.2g}) | z {max(s[0] for s in zs):.3g} ({max(s[1] for s in zs):.2g}, norm "
                  f"{max(s[2] for s in zs):.2g}) | per row z norm-rel {[round(s[2], 4) for s in zs]}", flush=True)
        # all-reduces: per-row calls grouped by row (k-th call of a row = k-th call of the batched pass)
        ar_rows = {r: [] for r in range(B)}
        for row, xin, xout in ars[False]:
            ar_rows[row].append((xin, xout))
        nar = min(len(ar_rows[0]), len(ars[True]))
        first_ar = None
        for k in range(nar):
            _, bin_, bout = ars[True][k]
            ins = [stat(ar_rows[r][k][0][:, : T[r]], bin_[:, off[r]: off[r] + T[r]]) for r in range(B)]
            outs = [stat(ar_rows[r][k][1][: T[r]], bout[off[r]: off[r] + T[r]]) for r in range(B)]
            din, dout = max(x[0] for x in ins), max(x[0] for x in outs)
            if k < 12 or (first_ar is None and dout > 0):
                print(f"RES all_reduce {k:2d}: input (all chips) max|d| {din:.3g} | output max|d| {dout:.3g} "
                      f"(rel {max(x[1] for x in outs):.2g})", flush=True)
            if first_ar is None and dout > 0:
                first_ar = (k, din, dout)
        print(f"RES first all_reduce whose output differs: {first_ar} (call, input max|d|, output max|d|); an input "
              f"max|d| of 0 there = the all-reduce itself is not row-invariant", flush=True)
        for k in sa:
            for j, name in ((0, "conv"), (1, "rec")):
                per_slot = [stat(sa[k][j][s], sb[k][j][s]) for s in range(B)]
                print(f"RES state block {k} {name}: per slot max|d| {[round(p[0], 4) for p in per_slot]}", flush=True)
        print(f"RES first past 2% relative: {first}", flush=True)
        # per-row prefill time, ROWINV off vs on (toggled in process: common._ROWINV), start 0 into the dummy slot
        import time

        from ..tt import common as C

        m = g.model
        for T in (21, 64, 128, 256, 512, 1000):
            ids = torch.randint(1000, 100000, (T,), generator=gen)
            row = pt[3]
            ts = {}
            for on in (False, True, False, True):
                C._ROWINV = on
                m.prefill_row(ids, 0, m.dummy_slot, row, want_hidden=True)  # compile / warm
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                for _ in range(3):
                    m.prefill_row(ids, 0, m.dummy_slot, row, want_hidden=True)
                ttnn.synchronize_device(mesh)
                ts.setdefault(on, []).append((time.perf_counter() - t0) / 3 * 1e3)
            C._ROWINV = True
            print(f"RES prefill_row T={T}: ROWINV off {min(ts[False]):.1f} ms, on {min(ts[True]):.1f} ms", flush=True)
    finally:
        close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
