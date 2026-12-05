# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: tests/stream_probe.py output vs tests/stream_probe_ref.py: per layer and stage, rel distance to fp32 over the K
positions for the prefill-built (pf) and decode-built (dec) streams, and each stage's own contribution (the stage's
update, e.g. mid - in, vs the reference update).
  python tests/stream_probe_cmp.py DEV.pt REF.pt"""
import sys

import torch

dev, ref = torch.load(sys.argv[1]), torch.load(sys.argv[2])
R = ref["layers"]
rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())  # noqa: E731
pf = dev.get("pf", {})
dec = {L: v for (kind, L), v in dev.get("dec", {}).items() if kind == "layer"}
PLE_LAYER = 1  # its input is read after the PLE (tt/weight_cache.PLE_LAYER; no ttnn import here)
for L in sorted(pf):  # the layer's output: the next layer's input, or the flush before the PLE / after the last layer
    nxt = pf.get(L + 1, {})
    if "out_flush" in pf[L]:
        pf[L]["out"] = pf[L]["out_flush"]
    elif "in" in nxt and L + 1 != PLE_LAYER:
        pf[L]["out"] = nxt["in"]
print(
    "layer | pf in / attn_x / mid / mlp_x / out | dec out (vs ref mid, out) | pf / dec out | "
    "pf stage updates: attn (mid - in), moe (out - mid)"
)
for L in sorted(R):
    r, p = R[L], pf.get(L, {})
    cols = [f"{rel(p[k], r[k]):.4f}" if k in p else "  -   " for k in ("in", "attn_x", "mid", "mlp_x", "out")]
    d = dec.get(L)
    dc = f"{rel(d, r['mid']):.4f} {rel(d, r['out']):.4f}" if d is not None else "  -     -   "
    ratio = f"{rel(p['out'], r['out']) / rel(d, r['out']):.2f}" if d is not None and "out" in p else " - "
    upd = ""
    if all(k in p for k in ("in", "mid", "out")):
        upd = f"{rel(p['mid'] - p['in'], r['mid'] - r['in']):.4f} {rel(p['out'] - p['mid'], r['out'] - r['mid']):.4f}"
    print(f"L{L:02d} | " + " ".join(cols) + f" | {dc} | {ratio} | {upd}")
