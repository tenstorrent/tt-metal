"""Task 1296: is the text conditioning of forward 1 read row for row? Reads only, CPU, 2 threads.

CPU side: text-state.pt of this task's own run (prompt_embeds, text_token_tags). Device side: job 574's st-prompt.npy
(read with allow_pickle off). Prints summary numbers only and adds the key `text-align` to the check's JSON.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/home/smarton/fasth3/data/t1296/ref/ex4-158-s44")
ap.add_argument("--device-prompt", default="/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44.st-prompt.npy")
ap.add_argument("--out", default="/home/smarton/fasth3/data/t1296/fwd1-check.json")
a = ap.parse_args()
ref = Path(a.ref)
try:
    ts = torch.load(ref / "text-state.pt", weights_only=True)
except Exception:  # this task's own file, written by ref1296.py into its own output folder
    ts = torch.load(ref / "text-state.pt", weights_only=False)
vals = ts["values"]
pe = vals["prompt_embeds"].double()
pe = pe.reshape(-1, pe.shape[-1])
tags = vals.get("text_token_tags")
tags = None if tags is None else tags.flatten().long()
other = {k: (list(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in vals.items()}
del ts, vals
dp = torch.from_numpy(np.load(a.device_prompt, allow_pickle=False)).double()
dp = dp.reshape(-1, dp.shape[-1])
k, n = pe.shape[0], dp.shape[0]
R = dict(cpu_rows=k, device_rows=n, cpu_values=other)
print("values:", other)


def runs(mask):
    out, start = [], None
    for i, m in enumerate(mask.tolist() + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


cn, dn = pe.norm(dim=1), dp.norm(dim=1)
print(f"row norm CPU: median {cn.median():.1f}, max {cn.max():.1f} at {int(cn.argmax())}; device first {k}: median "
      f"{dn[:k].median():.1f}, max {dn[:k].max():.1f} at {int(dn[:k].argmax())}; device rows past {k}: median "
      f"{dn[k:].median():.1f}, max {dn[k:].max():.1f}")
big_c, big_d = (cn > 10 * cn.median()).nonzero().flatten().tolist(), (dn > 10 * dn[:k].median()).nonzero().flatten().tolist()
print(f"rows with a norm over 10x the median: CPU {big_c[:12]} ({len(big_c)}), device {big_d[:12]} ({len(big_d)})")
R.update(norm_cpu_median=float(cn.median()), norm_dev_median=float(dn[:k].median()), big_cpu=big_c[:40], big_dev=big_d[:40])

row_rel = (pe - dp[:k]).norm(dim=1) / cn.clamp_min(1e-30)
row_cos = torch.nn.functional.cosine_similarity(pe, dp[:k], dim=1)
bad = row_rel > 0.1
rr = runs(bad)
print(f"same index: rows over 10%: {int(bad.sum())} in {len(rr)} runs; first runs {rr[:8]}; longest "
      f"{max(rr, key=lambda r: r[1] - r[0]) if rr else None}")
R.update(same_index_rows_over_10pct=int(bad.sum()), same_index_runs=rr[:40])
if tags is not None and tags.shape[0] == k:
    for t in tags.unique().tolist():
        m = tags == t
        idx = m.nonzero().flatten()
        num = (pe[m] - dp[:k][m]).norm() / pe[m].norm()
        print(f"tag {t}: {int(m.sum())} rows ({int(idx.min())}-{int(idx.max())}, {len(runs(m))} runs): rel L2 {num:.4f}, "
              f"row rel median {row_rel[m].median():.4f}, rows over 10%: {int(bad[m].sum())}, row cosine median "
              f"{row_cos[m].median():.4f}, min {row_cos[m].min():.4f}")
        R[f"tag{t}"] = dict(rows=int(m.sum()), first=int(idx.min()), last=int(idx.max()), rel_l2=float(num),
                            row_rel_median=float(row_rel[m].median()), rows_over_10pct=int(bad[m].sum()),
                            row_cos_median=float(row_cos[m].median()))

# Row for row or shifted? Best device row (cosine over all device rows) for every CPU row.
pn = torch.nn.functional.normalize(pe.float(), dim=1)
dnn = torch.nn.functional.normalize(dp.float(), dim=1)
best = torch.empty(k, dtype=torch.long)
bcos = torch.empty(k)
for s in range(0, k, 256):
    c = pn[s : s + 256] @ dnn.T
    bcos[s : s + 256], best[s : s + 256] = c.max(dim=1)
off = best - torch.arange(k)
same = int((off == 0).sum())
vals_, counts = off.unique(return_counts=True)
top = sorted(zip(counts.tolist(), vals_.tolist()), reverse=True)[:5]
print(f"best-matching device row: the same index for {same} of {k} CPU rows; offsets (count, offset) {top}; cosine at "
      f"the best match median {bcos.median():.4f}, min {bcos.min():.4f}; at the same index median {row_cos.median():.4f}")
mov = off != 0
print(f"rows whose best match is another index: {int(mov.sum())}; of the rows over 10% at the same index: "
      f"{int((mov & bad).sum())}; their cosine at the best match median "
      f"{(bcos[mov].median() if mov.any() else float('nan')):.4f} against {(row_cos[mov].median() if mov.any() else float('nan')):.4f} at the same index")
R.update(best_same_index=same, best_offsets=top, best_cos_median=float(bcos.median()), best_cos_min=float(bcos.min()),
         moved=int(mov.sum()))

# Without the few very large rows, which carry most of the L2.
keep = torch.ones(k, dtype=torch.bool)
keep[big_c] = False
keep[[i for i in big_d if i < k]] = False
x, y = pe[keep], dp[:k][keep]
xc, yc = x.flatten() - x.mean(), y.flatten() - y.mean()
rel_k, pcc_k = float((x - y).norm() / x.norm()), float((xc @ yc) / (xc.norm() * yc.norm()))
print(f"without the {int((~keep).sum())} very large rows: rel L2 {rel_k:.4f}, PCC {pcc_k:.5f}; row rel median "
      f"{row_rel[keep].median():.4f}, 90th pct {row_rel[keep].quantile(0.9):.4f}, max {row_rel[keep].max():.3f}; rows over "
      f"10%: {int(bad[keep].sum())}, over 30%: {int((row_rel[keep] > 0.3).sum())}, over 100%: {int((row_rel[keep] > 1).sum())}")
R.update(rel_l2_without_big=rel_k, pcc_without_big=pcc_k, rows_over_30pct=int((row_rel[keep] > 0.3).sum()),
         rows_over_100pct=int((row_rel[keep] > 1).sum()), row_rel_p90=float(row_rel[keep].quantile(0.9)))
# Where along the presentation the error sits (8 equal parts of the CPU rows).
parts = [float(row_rel[keep & (torch.arange(k) // max(1, k // 8) == i)].median()) for i in range(8)]
print("row rel median by eighth of the rows:", [round(p, 4) for p in parts])
R.update(row_rel_by_eighth=parts)
# The device rows past the CPU's: padding, or more presentation?
if n > k:
    c = torch.nn.functional.cosine_similarity(dp[k:], dp[k - 1 : k].expand(n - k, -1), dim=1)
    uniq = int(torch.unique(dp[k:].float(), dim=0).shape[0])
    print(f"device rows {k}-{n - 1}: {uniq} distinct rows; cosine with device row {k - 1}: median {c.median():.4f}")
    R.update(device_tail_distinct=uniq)

out = Path(a.out)
doc = json.loads(out.read_text()) if out.exists() else {}
doc["text-align"] = R
tmp = out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(doc, indent=1))
tmp.replace(out)
print("wrote", out)
