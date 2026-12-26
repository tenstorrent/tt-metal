# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Compare TT logits with the fp32 reference (numpy/torch only).

A reference set is a folder: ``texts.json`` [{name, kind, ids, kinds}] and ``<name>.safetensors`` with
  pos      [P]     scored positions p; row r is the next-token distribution after ids[:pos[r] + 1]
  logprobs [P, V]  fp32 reference log-probabilities, stored as fp16
  lse      [P]     logsumexp of the reference logits: logits = logprobs + lse

From Python: ``rows = compare_text(set_dir, name, tt_logits)`` with tt_logits [P, V] (softcapped logits, or
log-probs) for the positions in ``pos``, in order; ``report({name: rows})`` prints the buckets.
From files: ``python compare.py SET_DIR TT_DIR``; TT_DIR/<name>.safetensors holds ``logits`` [P, V], or [Q, V] plus
``pos`` [Q] when only some positions were run.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

_EDGES = (0, 512, 2048, 8192, 12288, 24576, 31744, 49152, 81920, 122880, 159744, 253952, 327680, 458752, 1 << 21)
BUCKETS = tuple(zip(_EDGES, _EDGES[1:]))


def position_metrics(ref_lp, tt_logits):
    """Per row: KL(ref || tt) in nats, top-1 agreement, least-squares gain of the centered logits."""
    p = ref_lp.float()
    t = tt_logits.float()
    q = t - t.logsumexp(-1, keepdim=True)
    kl = (p.exp() * (p - q)).sum(-1).clamp(min=0)
    a, b = p - p.mean(-1, keepdim=True), t - t.mean(-1, keepdim=True)
    gain = (a * b).sum(-1) / (a * a).sum(-1)
    return dict(kl=kl, top1=(p.argmax(-1) == t.argmax(-1)).float(), gain=gain)


def compare_text(set_dir, name, tt_logits, tt_pos=None, blk=256):
    with safe_open(f"{set_dir}/{name}.safetensors", "pt") as f:
        pos = f.get_tensor("pos")
        rows = torch.arange(len(pos))
        if tt_pos is not None:
            where = {int(p): r for r, p in enumerate(pos)}
            rows = torch.tensor([where[int(p)] for p in tt_pos])
        assert len(rows) == tt_logits.shape[0], (len(rows), tt_logits.shape)
        lp = f.get_tensor("logprobs")[rows]
    assert torch.isfinite(tt_logits).all(), "TT logits contain NaN or inf"
    parts = [position_metrics(lp[a : a + blk], tt_logits[a : a + blk]) for a in range(0, len(rows), blk)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]} | {"pos": pos[rows]}


def summary(m):
    return dict(
        n=len(m["kl"]),
        kl_mean=m["kl"].mean().item(),
        kl_p95=m["kl"].quantile(0.95).item(),
        kl_p50=m["kl"].median().item(),
        kl_max=m["kl"].max().item(),
        top1=m["top1"].mean().item(),
        gain=m["gain"].mean().item(),
    )


def report(results, buckets=BUCKETS):
    line = lambda n, s: print(
        f"{n:28s} {s['n']:6d} {s['kl_mean']:9.5f} {s['kl_p95']:9.5f} {s['kl_max']:9.4f} "
        f"{100 * s['top1']:7.2f} {s['gain']:8.4f}"
    )
    print(f"{'':28s} {'n':>6s} {'KL mean':>9s} {'KL p95':>9s} {'KL max':>9s} {'top-1 %':>7s} {'gain':>8s}")
    for name, m in results.items():
        line(name, summary(m))
    allm = {k: torch.cat([m[k] for m in results.values()]) for k in ("kl", "top1", "gain", "pos")}
    for lo, hi in buckets:
        s = (allm["pos"] >= lo) & (allm["pos"] < hi)
        if s.any():
            line(f"positions {lo}..{hi - 1}", summary({k: v[s] for k, v in allm.items()}))
    line("all", summary(allm))
    return summary(allm)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("set_dir")
    p.add_argument("tt_dir")
    a = p.parse_args()
    out = {}
    for t in json.loads((Path(a.set_dir) / "texts.json").read_text()):
        f = Path(a.tt_dir) / f"{t['name']}.safetensors"
        if f.exists():
            d = load_file(str(f))
            out[t["name"]] = compare_text(a.set_dir, t["name"], d["logits"], d.get("pos"))
    report(out)
