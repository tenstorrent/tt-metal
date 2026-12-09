#!/usr/bin/env python3
"""Task 1577: where inside a block the device's error is added, read from the two dumps alone (no weights, no forward).

For each chosen device block i (authors' block kept[i]):
 1. the norm kernels' own error: the authors' norm1 / norm2 with AdaLN recomputed in float32 from the DEVICE's own
    input (block input -> n1, ares -> n2, with the CPU run's AdaLN rows) against what the device wrote. The norm's
    learned weight is fitted on the CPU dump itself and must reproduce the CPU's own n1 / n2 on held-out rows (check column).
 2. the error each half adds: attention half = (ares - in), feed-forward half = (out - ares), device minus CPU, as a
    share of the CPU's stream, beside the size of the half's update and the floor that bf16 storage of the dump gives.
 3. where the error sits at the block's output: per latent frame (video rows by position id) and the share in the 1 %
    of channels that carry the most signal.

Usage: local1577.py <cpu run dir> <dev dump dir> <out.md> <out.json> <dev blocks, e.g. 0,10,20>
"""
import gc
import json
import os
import sys

import torch

import cmp1577 as C

cpu_run, dev_dir, out_md, out_js = sys.argv[1:5]
want = [int(x) for x in sys.argv[5].split(",")]
torch.set_num_threads(int(os.environ.get("LOCAL1577_THREADS", "4")))
cb = os.path.join(cpu_run, "blocks")
db = os.path.join(dev_dir, "blocks") if os.path.isdir(os.path.join(dev_dir, "blocks")) else dev_dir
notes = []
kept = json.load(open(os.path.join(cb, "blocks.json")))["kept"]
lay = C.load(os.path.join(cb, "layout.pt"))
entry = C.load(os.path.join(db, "entry.pt"))
meta = json.load(open(os.path.join(db, "meta.json"))) if os.path.exists(os.path.join(db, "meta.json")) else {}
rm = C.build_rowmap(entry, lay, meta, notes)
assert rm is not None, notes
bin_ = C.load(os.path.join(cb, "block-in.pt"))
adaln = bin_["adaln_indices"].reshape(-1).long()
SEG = {"video": rm.masks["video"], "audio": rm.masks["audio"]}
frame_id = lay["position_ids"][:, 0].double()


def name(n, kind):
    return f"block{n:02d}.pt" if kind == "out" else f"block{n:02d}-{kind}.pt"


def cpu_t(a, kind):
    if a < 0:
        return C.rows2d(bin_["hidden"]).float()
    return C.rows2d(C.tens(C.load(os.path.join(cb, name(a, kind))))).float()


def dev_t(i, kind):
    p = os.path.join(db, "hidden-in.pt" if i < 0 else name(i, kind))
    if not os.path.exists(p):
        return None
    return C.rows2d(C.tens(C.load(p)))[rm.dev_of_cpu].float()


def sums(d, c, chunk=4096):
    """per row: sum (d-c)^2 and sum c^2, float64"""
    e2 = torch.empty(c.shape[0], dtype=torch.float64)
    c2 = torch.empty(c.shape[0], dtype=torch.float64)
    for s in range(0, c.shape[0], chunk):
        a, b = d[s : s + chunk].double(), c[s : s + chunk].double()
        e2[s : s + chunk] = ((a - b) ** 2).sum(1)
        c2[s : s + chunk] = (b**2).sum(1)
    return e2, c2


def rel(d, c):
    e2, c2 = sums(d, c)
    return {k: float((e2[m].sum() / c2[m].sum()).sqrt()) for k, m in SEG.items()}


def norm_rms(x, eps):
    x = x.double()
    return (x / ((x**2).mean(1, keepdim=True) + eps).sqrt()).float()


# The authors' block (diffusers transformer_minimax_h3.py:336-374): nn.RMSNorm with a learned weight per channel, then
# times (1 + scale row) plus shift row. The AdaLN rows are in the order shift, scale, gate (attention), shift, scale,
# gate (feed-forward). The norm's weight is not in the dumps: it is fitted per channel on half the sample rows of the
# CPU dump and checked on the other half.
NORMS = {"rms norm eps 1e-6": lambda x: norm_rms(x, 1e-6), "rms norm eps 1e-5": lambda x: norm_rms(x, 1e-5), "rms norm eps 1e-8": lambda x: norm_rms(x, 1e-8)}


def find_norm(x, y, mod, idx, p, q):
    """fit the norm weight on even sample rows, check on odd ones; returns (check err, norm name, weight)"""
    best = (9e9, None, None)
    fit, chk = idx[0::2], idx[1::2]
    for nn, fn in NORMS.items():
        ad = adaln[fit]
        zs = fn(x[fit]).double() * (1 + mod[p][ad].double())
        w = (zs * (y[fit].double() - mod[q][ad].double())).sum(0) / (zs * zs).sum(0).clamp_min(1e-30)
        ad = adaln[chk]
        pred = fn(x[chk]).double() * w * (1 + mod[p][ad].double()) + mod[q][ad].double()
        yy = y[chk].double()
        err = float(((pred - yy) ** 2).sum().sqrt() / (yy**2).sum().sqrt())
        if err < best[0]:
            best = (err, nn, w.float())
    return best


def apply_norm(x, mod, nn, w, p, q, chunk=4096):
    out = torch.empty_like(x)
    for s in range(0, x.shape[0], chunk):
        ad = adaln[s : s + chunk]
        out[s : s + chunk] = NORMS[nn](x[s : s + chunk]) * w * (1 + mod[p][ad].float()) + mod[q][ad].float()
    return out


def bf(x):
    return x.to(torch.bfloat16).float()


def half(d0, d1, c0, c1):
    """error the half adds: (d1-d0)-(c1-c0); returns per segment: share of the stream c1, share of the update, update size,
    and the same share-of-stream when the CPU tensors are only stored in bf16 (the dump's own rounding)"""
    res = {}
    dd, dc = d1 - d0, c1 - c0
    e2, u2 = sums(dd, dc)
    s2 = (c1.double() ** 2).sum(1)
    f2, _ = sums(bf(c1) - bf(c0), dc)
    for k, m in SEG.items():
        res[k] = {
            "of_stream": float((e2[m].sum() / s2[m].sum()).sqrt()),
            "of_update": float((e2[m].sum() / u2[m].sum()).sqrt()),
            "update_of_stream": float((u2[m].sum() / s2[m].sum()).sqrt()),
            "bf16_floor_of_stream": float((f2[m].sum() / s2[m].sum()).sqrt()),
        }
    del dd, dc
    return res


idx = torch.linspace(0, rm.n - 1, 3000).long().unique()
rows = []
for i in want:
    a = kept[i]
    r = {"dev_block": i, "cpu_block": a}
    print(f"block {i:02d} (authors' {a:02d})", flush=True)
    mod = C.load(os.path.join(cb, name(a, "mod")))
    mod = [m.float().reshape(-1, m.shape[-1]) for m in mod]
    c_in, d_in = cpu_t(kept[i - 1] if i else -1, "out"), dev_t(i - 1 if i else -1, "out")
    r["in"] = rel(d_in, c_in)
    r["stream_rms"] = {k: float((c_in[m].double() ** 2).mean().sqrt()) for k, m in SEG.items()}
    # norm1
    c_n1, d_n1 = cpu_t(a, "n1"), dev_t(i, "n1")
    p, q = 1, 0
    err, nn, w = find_norm(c_in, c_n1, mod, idx, p, q)
    r["norm1_formula"] = {"check": err, "norm": nn, "scale_row": p, "shift_row": q}
    if d_n1 is not None and err < 2e-3:
        pred = apply_norm(d_in, mod, nn, w, p, q)
        r["n1_own"] = rel(d_n1, pred)  # device kernel against the authors' formula on the device's own input
        r["n1_carried"] = rel(pred, c_n1)  # the input error as it looks after an exact norm
        r["n1_total"] = rel(d_n1, c_n1)
        del pred
    del c_n1, d_n1
    gc.collect()
    # attention half
    c_ar, d_ar = cpu_t(a, "ares"), dev_t(i, "ares")
    if d_ar is not None:
        r["attn_half"] = half(d_in, d_ar, c_in, c_ar)
        r["ares"] = rel(d_ar, c_ar)
    del c_in, d_in
    gc.collect()
    # norm2
    c_n2, d_n2 = cpu_t(a, "n2"), dev_t(i, "n2")
    p, q = 4, 3
    err, nn, w = find_norm(c_ar, c_n2, mod, idx, p, q)
    r["norm2_formula"] = {"check": err, "norm": nn, "scale_row": p, "shift_row": q}
    if d_n2 is not None and d_ar is not None and err < 2e-3:
        pred = apply_norm(d_ar, mod, nn, w, p, q)
        r["n2_own"] = rel(d_n2, pred)
        r["n2_carried"] = rel(pred, c_n2)
        r["n2_total"] = rel(d_n2, c_n2)
        del pred
    del c_n2, d_n2
    gc.collect()
    # feed-forward half and the output
    c_out, d_out = cpu_t(a, "out"), dev_t(i, "out")
    if d_ar is not None:
        r["ff_half"] = half(d_ar, d_out, c_ar, c_out)
    r["out"] = rel(d_out, c_out)
    e2, c2 = sums(d_out, c_out)
    vm = SEG["video"]
    fr = {}
    for f in frame_id[vm].unique().tolist():
        m = vm & (frame_id == f)
        fr[str(int(f))] = float((e2[m].sum() / c2[m].sum()).sqrt())
    r["out_by_frame"] = fr
    ech = ((d_out[vm] - c_out[vm]).double() ** 2).sum(0)
    cch = (c_out[vm].double() ** 2).sum(0)
    top = cch.topk(max(1, cch.numel() // 100)).indices
    r["top1pct_channels"] = {"signal_share": float(cch[top].sum() / cch.sum()), "error_share": float(ech[top].sum() / ech.sum())}
    del c_ar, d_ar, c_out, d_out, e2, c2
    gc.collect()
    rows.append(r)
    json.dump({"rows": rows, "notes": notes}, open(out_js, "w"), indent=1)


def pc(x):
    return "-" if x is None else f"{100 * x:.2f} %"


L = ["# Task 1577: inside the blocks, from the dumps (video rows; audio in the JSON)", ""]
L += ["Device arm O with the CPU prompt rows (blx04 job 350) against the authors' float32 CPU forward 0. Relative L2.", ""]
L += ["## Norm kernels: the device's norm against the authors' formula on the device's own input", ""]
L += ["| device block (authors') | norm1 own | norm1 carried in | norm1 total | norm2 own | norm2 carried in | norm2 total | formula check n1 / n2 |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    g = lambda k: pc(r[k]["video"]) if k in r else "-"
    L.append(
        f"| {r['dev_block']:02d} ({r['cpu_block']:02d}) | {g('n1_own')} | {g('n1_carried')} | {g('n1_total')} | {g('n2_own')} | {g('n2_carried')} | {g('n2_total')} | "
        f"{r['norm1_formula']['check']:.1e} / {r['norm2_formula']['check']:.1e} |"
    )
f0 = rows[0]["norm1_formula"] if rows else {}
L += ["", f"Formula found on the CPU dump: {f0.get('norm')}, times (1 + AdaLN row {f0.get('scale_row')}), plus AdaLN row {f0.get('shift_row')} for norm1; "
      f"rows {rows[0]['norm2_formula'].get('scale_row')} and {rows[0]['norm2_formula'].get('shift_row')} for norm2." if rows else ""]
L += ["", "## Error each half adds (share of the CPU's stream after the half), the half's update, the floor from bf16 storage", ""]
L += ["| device block (authors') | in | attention half adds | its update | bf16 floor | after attention | feed-forward half adds | its update | bf16 floor | out |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    A, F = r.get("attn_half", {}).get("video"), r.get("ff_half", {}).get("video")
    h = lambda x, k: pc(x[k]) if x else "-"
    L.append(
        f"| {r['dev_block']:02d} ({r['cpu_block']:02d}) | {pc(r['in']['video'])} | {h(A, 'of_stream')} | {h(A, 'update_of_stream')} | {h(A, 'bf16_floor_of_stream')} | "
        f"{pc(r['ares']['video']) if 'ares' in r else '-'} | {h(F, 'of_stream')} | {h(F, 'update_of_stream')} | {h(F, 'bf16_floor_of_stream')} | {pc(r['out']['video'])} |"
    )
L += ["", "## Output error by latent frame (video rows by position id) and in the 1 % strongest channels", ""]
for r in rows:
    fr = r["out_by_frame"]
    t = r["top1pct_channels"]
    L.append(f"- block {r['dev_block']:02d}: frames " + " ".join(f"{100 * v:.1f}" for v in fr.values()) + f" %; the 1 % strongest channels hold {100 * t['signal_share']:.0f} % of the signal and {100 * t['error_share']:.0f} % of the error; stream rms {r['stream_rms']['video']:.2f}")
if notes:
    L += ["", "Notes: " + "; ".join(notes)]
open(out_md, "w").write("\n".join(L) + "\n")
print("LOCAL1577 done", out_md, flush=True)
