"""src1517c.py <text-state.pt of the reference> <f00-p.npy of a device dump>: the device's prompt rows against the
float32 reference's, by tag run. Tag 1 = text rows (the picture label, then the prompt text), tag 0 = the vision block
(vision_start, the picture tokens, vision_end): packing.py MINIMAX_H3_TEXT_TAG = 1, MINIMAX_H3_VIDEO_TAG = 0."""
import sys

import numpy as np
import torch

v = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["values"]
tags = v["text_token_tags"].flatten().numpy()
runs, s = [], 0
for i in range(1, len(tags) + 1):
    if i == len(tags) or tags[i] != tags[s]:
        runs.append((int(tags[s]), s, i - 1))
        s = i
n = len(tags)
print("tag runs (tag, first row, last row):", runs, "; prompt of", len(v["prompt"]), "characters")
pe = v["prompt_embeds"].float().reshape(-1, 5120)
p = torch.from_numpy(np.load(sys.argv[2])).float().reshape(-1, 5120)[:n]
print(f"all {n} rows: cosine {float((p * pe).sum() / (p.norm() * pe.norm())):.4f}, rel {float((p - pe).norm() / pe.norm()):.4f}")
rel = ((p - pe).norm(dim=-1) / pe.norm(dim=-1)).numpy()
err2 = ((p - pe) ** 2).sum(dim=-1).numpy()
for t, a, b in runs:
    r = rel[a : b + 1]
    print(
        f"run tag {t} ({'text' if t == 1 else 'vision block'}) rows {a}-{b}: {b - a + 1} rows, rel median {np.median(r):.4f}, "
        f"p90 {np.quantile(r, .9):.4f}, max {r.max():.4f} at row {a + int(r.argmax())}, share of the error power {err2[a:b + 1].sum() / err2.sum():.4f}"
    )
bad = np.nonzero(rel > 0.2)[0]
print("rows with rel over 0.2:", len(bad), "; first 40:", bad[:40].tolist())
print("median rel per 64-row window:", [round(float(np.median(rel[i : i + 64])), 3) for i in range(0, n, 64)])
rn, dn = pe.norm(dim=-1).numpy(), p.norm(dim=-1).numpy()
med = float(np.median(rn))
big = sorted(set(np.nonzero(rn > 10 * med)[0].tolist()) | set(np.nonzero(dn > 10 * med)[0].tolist()))
print(f"rows with a norm over 10x the median ({med:.0f}) on either side, as row: reference norm / device norm:")
print("  " + "; ".join(f"{i}: {rn[i]:.0f} / {dn[i]:.0f}" for i in big))
