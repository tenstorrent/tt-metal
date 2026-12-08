# SPDX-License-Identifier: Apache-2.0
"""Task 1517: the device's prompt rows beside the reference's, row by row (by token tag, by row norm, by position).

  src1517b.py <dump folder with f00-p.npy> <text-state.pt>
"""
import sys
from pathlib import Path

import numpy as np
import torch

d, text = Path(sys.argv[1]), Path(sys.argv[2])
st = torch.load(text, map_location="cpu", weights_only=False)
v = st["values"]
print("text-state keys:", {k: (tuple(x.shape), str(x.dtype)) if hasattr(x, "shape") else type(x).__name__ for k, x in v.items()})
pe = v["prompt_embeds"][0].float().numpy().astype(np.float64)
tags = v["text_token_tags"].numpy().reshape(-1)
p = np.load(d / "f00-p.npy").astype(np.float64)
n = len(pe)
print("device rows", p.shape, "reference rows", pe.shape, "tag values", {int(t): int((tags == t).sum()) for t in np.unique(tags)})
print("device rows beyond the reference's: rms", [round(float(np.sqrt((p[i] ** 2).mean())), 4) for i in range(n, len(p))])
a = p[:n]
dn, rn = np.linalg.norm(a, axis=1), np.linalg.norm(pe, axis=1)
per = np.linalg.norm(a - pe, axis=1) / (rn + 1e-30)
rc = (a * pe).sum(1) / (dn * rn + 1e-30)
print("row norm ref: median %.2f min %.2f max %.2f | dev: median %.2f min %.2f max %.2f" % (np.median(rn), rn.min(), rn.max(), np.median(dn), dn.min(), dn.max()))
for name, m in [("tag 0", tags[:n] == 0), ("tag other", tags[:n] != 0)]:
    if m.sum() == 0:
        continue
    da, db = a[m], pe[m]
    print("%s: rows %d  rel %.4f  cosine %.6f  row rel median %.4f p90 %.4f max %.3f  row cosine median %.6f min %.4f  share of error power %.3f" % (
        name, m.sum(), np.linalg.norm(da - db) / np.linalg.norm(db), (da * db).sum() / (np.linalg.norm(da) * np.linalg.norm(db)),
        np.median(per[m]), np.percentile(per[m], 90), per[m].max(), np.median(rc[m]), rc[m].min(),
        ((da - db) ** 2).sum() / ((a - pe) ** 2).sum()))
worst = np.argsort(-np.linalg.norm(a - pe, axis=1))[:12]
print("rows with the largest error (row, tag, ref norm, dev norm, rel, cosine):")
for i in worst:
    print("  %4d tag %d  %9.2f %9.2f  rel %.3f  cos %.4f" % (i, tags[i], rn[i], dn[i], per[i], rc[i]))
print("row rel histogram (edges 0, .01, .02, .05, .1, .2, .5, 1, inf):", np.histogram(per, [0, .01, .02, .05, .1, .2, .5, 1, 1e9])[0].tolist())
# without the rows whose reference norm is an outlier
big = rn > 5 * np.median(rn)
print("rows with ref norm over 5x median: %d at %s" % (big.sum(), np.nonzero(big)[0][:20].tolist()))
m = ~big
print("without them: rel %.4f cosine %.6f" % (np.linalg.norm(a[m] - pe[m]) / np.linalg.norm(pe[m]), (a[m] * pe[m]).sum() / (np.linalg.norm(a[m]) * np.linalg.norm(pe[m]))))
# is one side a shifted copy of the other?
for s in (-2, -1, 1, 2):
    x, y = (a[s:], pe[:-s]) if s > 0 else (a[:s], pe[-s:])
    print("shift %+d: cosine %.4f" % (s, (x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y))))
