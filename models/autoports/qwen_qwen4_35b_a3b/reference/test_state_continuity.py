#!/usr/bin/env python3
"""(a) prefill N + decode token N+1 == prefill N+1 (last position);
(b) chunked prefill == one-shot prefill (all positions);
also several decode steps vs one-shot. Real checkpoint."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import Qwen4Ref, chat_ids, load_tokenizer  # noqa: E402


def stats(a, b):
    d = (a - b).abs()
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (la.exp() * (la - lb)).sum(-1).max().item()
    return f"max|d|={d.max().item():.3e} (max|logit| {a.abs().max().item():.1f}) maxKL={kl:.2e} top1_agree={(a.argmax(-1)==b.argmax(-1)).float().mean().item():.3f}"


def main():
    tok = load_tokenizer()
    m = Qwen4Ref()
    msgs = [
        {
            "role": "user",
            "content": "Write a Python function that returns the n-th Fibonacci number iteratively, "
            "then explain its time complexity. Also mention how memoization would change a recursive version.",
        }
    ]
    ids = chat_ids(tok, msgs, reasoning_effort="off")
    ids = ids + tok.encode(
        "Here is an iterative implementation:\n\n```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\n"
    )
    N = len(ids) - 4
    full = torch.tensor(ids)
    print(f"sequence {len(ids)} tokens; N={N}")
    t0 = time.time()
    ref_all = m.forward(full, m.new_state())  # one-shot all positions
    print(f"one-shot prefill {len(ids)} tok: {time.time()-t0:.1f}s")
    # (a) prefill N then decode 4 tokens
    st = m.new_state()
    m.forward(full[:N], st, logits_positions="none")
    dec = torch.cat([m.decode(int(full[N + i]), st) for i in range(4)], 0)
    print("(a) prefill N + decode 4 vs one-shot positions N..N+3:", stats(ref_all[N : N + 4], dec))
    # (b) chunked prefill (uneven chunks crossing GDN 64-chunk and QSA block-of-4 boundaries)
    st = m.new_state()
    cuts = [0, 37, 50, 90, len(ids)]
    parts = [m.forward(full[a:b], st) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    ch = torch.cat(parts, 0)
    print(f"(b) chunked prefill {cuts} vs one-shot (all positions):", stats(ref_all, ch))
    # (b') GDN recurrent vs chunk algorithm on a decode token (force chunk path for T=1)
    st1 = m.new_state()
    m.forward(full[:N], st1, logits_positions="none")
    st2 = st1.clone()
    x1 = m.forward(full[N : N + 1], st1)
    x2 = m.forward(full[N : N + 1], st2, force_chunk_gdn=True)
    print("(b') decode step GDN recurrent vs chunk kernel:", stats(x1, x2))


if __name__ == "__main__":
    main()
