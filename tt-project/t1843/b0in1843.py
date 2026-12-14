#!/usr/bin/env python3
"""Task 1843, order 5718: block 0's inputs, tensor by tensor. Ours on the device against the authors' fp32, beside the
authors' bf16 against their fp32, forward 1, text, seed 42. Run on the box: venv/bin/python -I bin1843/b0in1843.py
[DEV_OUTNAME]. Prints `B0OLD` (rows the block compares already hold), `B0IN {json}` (new rows) and `B0NOTE` lines.
Reads only."""
import json
import re
import sys
from pathlib import Path

import torch

Q = Path("/mnt/raid/smarton/fasth3-t1843")
A32 = Q / "blk-text-s42-fp32/blocks-f1"
A16 = Q / "ref-text-s42-bf16/blocks-f1"
DEV = Q / (sys.argv[1] if len(sys.argv) > 1 else "dev-b0in") / "blocks-f1"
DEV0 = Q / "dev-blocks/blocks-f1"
SCALES = (1, 4)  # scale_msa, scale_mlp: the device tables hold (1 + scale) * norm weight


def ld(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def rel(a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    r = float((a - b).norm() / b.norm().clamp_min(1e-30))
    am, bm = a - a.mean(), b - b.mean()
    return r, float((am @ bm) / (am.norm() * bm.norm()).clamp_min(1e-30))


def out(tag, **rec):
    print(tag, json.dumps(rec), flush=True)


def old_rows():
    want = re.compile(r"^(inputs\.|packed|proj_in|audio_proj_in|context_embedder|token_refiner|temb|rope|time_|"
                      r"endpoint_time|block00$|block00\.(adaln|norm1))")
    for fn in ("hand-f1-dev-vs-afp32.txt", "f1-dev-vs-abf16.txt", "f1-abf16-vs-afp32-early.txt",
               "T-f1-dev-aprompt-vs-abf16.txt"):
        path = Q / "cmp" / fn
        if not path.exists():
            out("B0NOTE", file=fn, missing=True)
            continue
        for line in path.read_text().splitlines():
            if not line.startswith("CMPBLK "):
                continue
            try:
                r = json.loads(line[7:])
            except ValueError:
                continue
            if not want.match(str(r.get("point", ""))):
                continue
            short = {}
            for k, v in r.items():
                if isinstance(v, dict) and "rel_l2" in v:
                    short[k] = [round(100 * v["rel_l2"], 4), v.get("pcc")]
                elif k in ("rel_l2", "pcc", "equal", "max_abs"):
                    short[k] = v
            out("B0OLD", file=fn, point=r["point"], **short)


def casts():
    """The yardstick the authors' bf16 run cannot give: their fp32 projection outputs cast to bf16, as their blocks
    take them."""
    for n in ("proj_in", "audio_proj_in"):
        t = ld(A32 / f"{n}.pt")
        t16 = ld(A16 / f"{n}.pt")
        r, p = rel(t.to(torch.bfloat16).float(), t.float())
        r2, p2 = rel(t16.float(), t.float())
        d = ld(DEV0 / f"{n}.pt")
        out("B0IN", point=f"{n}: their fp32 output cast to bf16 against itself", rel_pct=round(100 * r, 4), pcc=p,
            their_bf16_run_vs_fp32_pct=round(100 * r2, 5), dtype_fp32_run=str(t.dtype), dtype_bf16_run=str(t16.dtype),
            dtype_ours=str(d.dtype), shape_theirs=list(t.shape), shape_ours=list(d.shape))


def rows2d(t):
    return t.reshape(-1, t.shape[-1])


def modulation():
    names = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]
    t32 = [rows2d(ld(A32 / f"block00.adaln_proj.{p}.pt")).float() for p in range(6)]
    t16 = [rows2d(ld(A16 / f"block00.adaln_proj.{p}.pt")) for p in range(6)]
    inp = ld(A32 / "inputs.pt")
    their_idx = inp["timestep_indices"].reshape(-1).long() * 3 + inp["token_tags"].reshape(-1).long()
    seq = their_idx.numel()
    cnt_t = torch.bincount(their_idx, minlength=t32[0].shape[0]).double()
    for p in range(6):  # the control alone, a token: their bf16 rows against their fp32 rows
        a, b = t16[p].float(), t32[p]
        if p in SCALES:
            a, b = 1 + a, 1 + b
        num = float((cnt_t * (a - b).double().pow(2).sum(1)).sum())
        den = float((cnt_t * b.double().pow(2).sum(1)).sum())
        out("B0IN", point=f"modulation {names[p]}: their bf16 against fp32, a token" + (" (as 1 + scale)" if p in SCALES else ""),
            rel_pct=round(100 * (num / den) ** 0.5, 4), dtype_bf16_run=str(t16[p].dtype), rows=list(t16[p].shape))
    if not (DEV / "block00.in.mod0.pt").exists():
        out("B0NOTE", ours="no block00.in.mod*.pt yet", dir=str(DEV))
        return
    m = [rows2d(ld(DEV / f"block00.in.mod{p}.pt")) for p in range(6)]
    out("B0NOTE", ours_table=list(m[0].shape), ours_dtype=str(m[0].dtype), theirs_table=list(t32[0].shape))
    w = {}
    for k, nm in ((1, "norm1"), (4, "norm2")):
        f = DEV / f"block00.in.{nm}_w.pt"
        if f.exists():
            w[k] = ld(f).reshape(-1).float()
            out("B0NOTE", norm_weight=nm, shape=list(w[k].shape), mean=float(w[k].mean()), std=float(w[k].std()))
    our_idx = None
    f = DEV / "block00.in.adaln_indices.pt"
    if f.exists():
        raw = ld(f)
        our_idx = raw.reshape(-1).long()[:seq]
        out("B0NOTE", ours_adaln_indices=list(raw.shape), dtype=str(raw.dtype), first_rows=seq,
            padding_values=sorted(set(raw.reshape(-1)[seq:].long().tolist()))[:8])
    if our_idx is None:  # no index read: pair each of their rows with the nearest of ours on the gate
        d = torch.cdist(t32[2].double(), m[2].double())
        best = d.argmin(1)
        our_idx = best[their_idx]
        out("B0NOTE", pairing="nearest gate row (no index read)", their_row_to_ours=best.tolist())
    pairs = torch.stack([our_idx, their_idx], 1)
    uniq, counts = torch.unique(pairs, dim=0, return_counts=True)
    out("B0NOTE", row_pairs_ours_theirs_count=[[int(a), int(b), int(c)] for (a, b), c in zip(uniq.tolist(), counts.tolist())])
    for p in range(6):
        for folded in ((False, True) if p in SCALES else (False,)):
            ours, th32, th16 = m[p].float(), t32[p], t16[p].float()
            what = names[p]
            if p in SCALES:
                if folded:
                    if p not in w:
                        continue
                    th32, th16 = (1 + th32) * w[p], (1 + th16) * w[p]
                    what += " as (1 + scale) * norm weight (the device's bf16 weight on every side)"
                else:
                    if p not in w:
                        continue
                    ours = ours / w[p]  # undo the fold: 1 + scale
                    th32, th16 = 1 + th32, 1 + th16
                    what += " as 1 + scale (fold undone with the device's weight)"
            num = den = num16 = 0.0
            xs, ys = [], []
            for (o, t), c in zip(uniq.tolist(), counts.tolist()):
                num += c * float((ours[o] - th32[t]).double().pow(2).sum())
                num16 += c * float((th16[t] - th32[t]).double().pow(2).sum())
                den += c * float(th32[t].double().pow(2).sum())
                xs.append(ours[o])
                ys.append(th32[t])
            _, pcc = rel(torch.cat(xs), torch.cat(ys))
            out("B0IN", point=f"modulation {what}: a token", ours_vs_fp32_pct=round(100 * (num / den) ** 0.5, 4),
                their_bf16_vs_fp32_pct=round(100 * (num16 / den) ** 0.5, 4), pcc_ours_rows=pcc)


def rope():
    th = [ld(A32 / "rope.0.pt"), ld(A32 / "rope.1.pt")]
    th16 = [ld(A16 / "rope.0.pt"), ld(A16 / "rope.1.pt")]
    for k in range(2):
        r, p = rel(th16[k].float(), th[k].float())
        out("B0IN", point=f"rope.{k}: their bf16 run against fp32", rel_pct=round(100 * r, 5), pcc=p,
            dtype_bf16_run=str(th16[k].dtype), shape=list(th[k].shape))
        r, p = rel(th[k].to(torch.bfloat16).float(), th[k].float())
        out("B0IN", point=f"rope.{k}: their fp32 table cast to bf16 against itself", rel_pct=round(100 * r, 4), pcc=p)
    for nm in ("rope_cos", "rope_sin"):
        f = DEV / f"block00.in.{nm}.pt"
        if not f.exists():
            out("B0NOTE", ours=f"no {f.name} yet")
            continue
        o = rows2d(ld(f))
        res = []
        for k in range(2):
            t = th[k].float()
            cands = {"as is": o}
            if o.shape[1] == 2 * t.shape[1]:
                cands = {"even columns": o[:, 0::2], "odd columns": o[:, 1::2], "first half": o[:, : t.shape[1]],
                         "second half": o[:, t.shape[1]:]}
            for how, c in cands.items():
                if tuple(c.shape) == tuple(t.shape):
                    r, p = rel(c.float(), t)
                    res.append((r, p, f"rope.{k}", how))
        res.sort()
        out("B0IN", point=f"{nm} as block 0 gets it", ours_shape=list(o.shape), ours_dtype=str(o.dtype),
            best=[{"against": a, "how": h, "rel_pct": round(100 * r, 4), "pcc": p} for r, p, a, h in res[:3]])
        if res:
            continue
        # widths differ: pair each of our columns with the nearest of theirs (on every 37th row), then all rows
        sub = torch.arange(0, o.shape[0], 37)
        both = torch.cat([th[0].float(), th[1].float()], 1)
        d = torch.cdist(o[sub].double().T.contiguous(), both[sub].double().T.contiguous())
        best = d.argmin(1)
        on = o[sub].double().norm(dim=0)
        const = [(c, round(float(o[:, c].min()), 4), round(float(o[:, c].max()), 4)) for c in range(o.shape[1])
                 if float(o[:, c].max() - o[:, c].min()) < 1e-6]
        ncols = th[0].shape[1]
        out("B0NOTE", ours=nm, column_pairs_first_16=[[c, f"rope.{int(b) // ncols}", int(b) % ncols, round(float(d[c, b] / on[c].clamp_min(1e-30)), 5)]
                                                    for c, b in enumerate(best.tolist())][:16],
            constant_columns=len(const), constant_first=const[:4],
            their_columns_used={f"rope.{k}": len({int(b) % ncols for b in best.tolist() if int(b) // ncols == k}) for k in range(2)})
        keep = [c for c in range(o.shape[1]) if c not in {x[0] for x in const}]
        mapped = both[:, best[keep]]
        r, p = rel(o[:, keep].float(), mapped)
        r16, _ = rel(mapped.to(torch.bfloat16).float(), mapped)
        lay = {"text": (0, 100), "audio": (100, 456), "video": (456, o.shape[0])}
        by = {k: round(100 * rel(o[a:b][:, keep].float(), mapped[a:b])[0], 5) for k, (a, b) in lay.items()}
        out("B0IN", point=f"{nm} as block 0 gets it, columns paired by nearest", ours_shape=list(o.shape),
            ours_dtype=str(o.dtype), columns_compared=len(keep), rel_pct=round(100 * r, 5), pcc=p, by_stream_pct=by,
            their_table_cast_to_bf16_pct=round(100 * r16, 4), max_abs=float((o[:, keep].float() - mapped).abs().max()))


def tilerow():
    for k in range(2):
        f = DEV / f"block00.in.tilerow{k}.pt"
        if f.exists():
            t = ld(f)
            flat = t.reshape(-1, t.shape[-1])
            rec = {"shape": list(t.shape), "dtype": str(t.dtype)}
            if flat.shape[1] <= 64 and t.dtype.is_floating_point:
                rec["argmax_counts"] = torch.bincount(flat.float().argmax(1), minlength=flat.shape[1]).tolist()
                rec["row_sums"] = sorted(set(flat.float().sum(1).round().int().tolist()))[:6]
            else:
                rec["values"] = sorted(set(t.reshape(-1).long().tolist()))[:12]
            out("B0NOTE", tilerow=k, **rec)


if __name__ == "__main__":
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    for name, fn in (("old", old_rows), ("casts", casts), ("mod", modulation), ("rope", rope), ("tile", tilerow)):
        if part in ("all", name):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                out("B0NOTE", part=name, error=f"{type(exc).__name__}: {str(exc)[:300]}")
