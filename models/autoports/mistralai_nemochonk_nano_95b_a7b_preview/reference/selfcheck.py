"""Self-checks for reference/model.py.

1. prefill(T) == prefill(T-k) + k decode steps (logits and all states), fp32.
2. Same with the indexer top-k lowered to 8 so the sparse selection path runs on a short prompt.
3. Greedy generation of N tokens from a short chat prompt; prints the text.

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.reference.selfcheck [--gen 60] [--k 4]
"""
from __future__ import annotations

import argparse
import time

import torch

from . import model as ref
from .tok import decode, encode_chat


def cmp_states(a: ref.State, b: ref.State):
    worst = {}
    for name in ("gdp_S", "gdp_conv", "kv_K", "kv_V", "idx_K"):
        da, db = getattr(a, name), getattr(b, name)
        m = 0.0
        for k in da:
            x, y = da[k], db[k]
            assert x.shape == y.shape, (name, k, x.shape, y.shape)
            m = max(m, ((x - y).abs().max() / x.abs().max().clamp_min(1e-30)).item() if x.numel() else 0.0)
        worst[name] = m
    return worst


def split_check(m: ref.Reference, ids, k):
    T = len(ids)
    t0 = time.time()
    sa = m.new_state()
    la = m.forward(ids, sa)
    t1 = time.time()
    sb = m.new_state()
    lb = [m.forward(ids[: T - k], sb)[-1:]]
    for i in range(T - k, T - 1):
        lb.append(m.forward(ids[i : i + 1], sb))
    lb = torch.cat(lb)
    # lb[j] predicts position T-k+j  <->  la[T-k-1+j]
    ref_rows = la[T - k - 1 : T - 1]
    sb2 = sb.clone()
    last = m.forward(ids[T - 1 : T], sb2)
    lb = torch.cat([lb, last])
    ref_rows = la[T - k - 1 :]
    d = (lb - ref_rows).abs().max().item()
    rel = d / ref_rows.abs().max().item()
    agree = (lb.argmax(-1) == ref_rows.argmax(-1)).float().mean().item()
    print(f"  T={T} k={k}: prefill {t1 - t0:.1f}s; logits max|diff| {d:.3e} (rel {rel:.3e}), argmax agree {agree:.3f}")
    print("  state rel diffs:", {n: f"{v:.2e}" for n, v in cmp_states(sa, sb2).items()})
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=60)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--skip-split", action="store_true")
    a = ap.parse_args()
    m = ref.Reference()
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "In two or three sentences, explain why the sky is blue."},
    ]
    ids = encode_chat(msgs)
    print("prompt:", len(ids), "tokens:", repr(decode(ids)))
    if not a.skip_split:
        print("[1] prefill vs prefill+decode")
        r1 = split_check(m, ids, a.k)
        print("[2] same with indexer top-k = 8 (sparse selection active)")
        old = ref.I_TOPK
        ref.I_TOPK = 8
        r2 = split_check(m, ids, a.k)
        ref.I_TOPK = old
        print(f"split check: rel {r1:.2e} / {r2:.2e} -> {'PASS' if max(r1, r2) < 1e-4 else 'FAIL'}")
    print(f"[3] greedy {a.gen} tokens")
    st = m.new_state()
    t0 = time.time()
    lg = m.forward(ids, st)[-1]
    t1 = time.time()
    out = []
    for i in range(a.gen):
        nxt = int(lg.argmax())
        out.append(nxt)
        if nxt == 2:
            break
        lg = m.forward([nxt], st)[-1]
    t2 = time.time()
    print(f"  prefill {len(ids)} tok {t1 - t0:.1f}s; decode {len(out)} tok {t2 - t1:.1f}s ({(t2 - t1) / len(out):.2f} s/tok)")
    print("  ids:", out)
    print("  text:", repr(decode(out)))


if __name__ == "__main__":
    main()
