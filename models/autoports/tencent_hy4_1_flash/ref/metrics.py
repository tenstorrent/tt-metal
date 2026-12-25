# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""KL(ref || test) and top-1 agreement from logits.

  python metrics.py --text reason --test test_logits.npy [--test-pos positions.npy] [--buckets 0,512,1024,2048]

Logits files: .npy or .safetensors (key "logits") float32 [N, 120832], or raw .bin float32. Row n holds the logits
at position pos[n] (default 0..N-1); positions missing on either side are dropped. Prints one JSON line per bucket for
all positions and for the scored target tokens (score_mask / model_mask of the text, see texts.py).
"""
import argparse
import json
import os

import numpy as np
import torch

VOCAB = 120832


def load_logits(path):
    if path.endswith(".safetensors"):
        from safetensors import safe_open

        return safe_open(path, "pt").get_tensor("logits")
    if path.endswith(".npy"):
        a = np.load(path, mmap_mode="r")
    else:
        a = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, VOCAB)
    assert a.dtype == np.float32, f"{path}: {a.dtype}, want float32"
    return a


def compare(ref, test, chunk=256):
    """Per position: KL(ref || test) in nats, and whether the arg max agrees."""
    assert ref.shape == test.shape, (ref.shape, test.shape)
    kl, top1 = [], []
    for s in range(0, len(ref), chunk):
        r = torch.as_tensor(np.array(ref[s : s + chunk]) if isinstance(ref, np.ndarray) else ref[s : s + chunk]).double()
        t = torch.as_tensor(np.array(test[s : s + chunk]) if isinstance(test, np.ndarray) else test[s : s + chunk]).double()
        lr, lt = r.log_softmax(-1), t.log_softmax(-1)
        kl.append((lr.exp() * (lr - lt)).sum(-1))
        top1.append(r.argmax(-1) == t.argmax(-1))
    return torch.cat(kl).numpy(), torch.cat(top1).numpy()


def nll(logits, targets, chunk=256):
    out = []
    for s in range(0, len(targets), chunk):
        x = logits[s : s + chunk]
        x = torch.as_tensor(np.array(x) if isinstance(x, np.ndarray) else x).double().log_softmax(-1)
        out.append(-x.gather(1, torch.as_tensor(np.asarray(targets[s : s + chunk])).long()[:, None])[:, 0])
    return torch.cat(out).numpy()


def summary(kl, top1):
    if len(kl) == 0:
        return {"n": 0}
    return {
        "n": len(kl),
        "kl_mean": round(float(kl.mean()), 6),
        "kl_p95": round(float(np.percentile(kl, 95)), 6),
        "kl_max": round(float(kl.max()), 4),
        "top1": round(100 * float(top1.mean()), 2),
    }


def buckets(kl, top1, pos, edges, mask=None):
    """[(name, summary)], edges ascending; the last bucket is open."""
    keep = np.ones(len(pos), bool) if mask is None else mask
    rows = [("all", summary(kl[keep], top1[keep]))]
    for a, b in zip(edges, list(edges[1:]) + [1 << 40]):
        m = keep & (pos >= a) & (pos < b)
        if m.any():
            rows.append((f"{a}-{min(b, int(pos.max()) + 1)}", summary(kl[m], top1[m])))
    return rows


def target_mask(mask, pos):
    """A mask over tokens -> over logits rows (row at position i predicts token i + 1)."""
    m = np.append(mask, False)
    return m[np.asarray(pos) + 1]


def main():
    from goldens import Golden

    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--test-pos")
    ap.add_argument("--buckets", default="0,512,1024,1536,2048,4096,8192,16384,24576,32768")
    a = ap.parse_args()
    g = Golden(a.text)
    ref, rpos = g.logits(), g.logit_positions()
    test = load_logits(a.test)
    tpos = np.load(a.test_pos) if a.test_pos else np.arange(len(test))
    pos, ri, ti = np.intersect1d(rpos, tpos, return_indices=True)
    kl, top1 = compare(ref[ri], test[ti])
    edges = [int(x) for x in a.buckets.split(",")]
    for name, m in (("all tokens", None), ("scored", g.score_mask), ("model-written", g.model_mask)):
        for b, s in buckets(kl, top1, pos, edges, None if m is None else target_mask(m, pos)):
            print(json.dumps({"text": a.text, "targets": name, "positions": b, **s}))


if __name__ == "__main__":
    main()
