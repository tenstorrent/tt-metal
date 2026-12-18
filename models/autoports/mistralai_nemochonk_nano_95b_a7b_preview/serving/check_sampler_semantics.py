"""Host-only check: the device sampler's distribution (tt/generator.py + TTSampling, as serving/stub_adapter.py
emulates it: grammar bitmask -> top-32 candidates -> min_p on the candidates -> top-k -> temperature -> top-p) equals
vLLM's host sampling distribution (plugin host path: grammar bitmask -> temperature -> MinPLogitsProcessor ->
apply_top_k_top_p -> softmax), computed with vLLM's own code.

Run WITHOUT the TT plugin and with the device-free ttnn (no board is touched):
  VLLM_PLUGINS= PYTHONPATH=serving/fake_ttnn:serving:$TT_METAL python serving/check_sampler_semantics.py
Exit 1 if a case that must match differs by more than TOL in total variation.

Must match: greedy, or an explicit top_k <= 32 (also what a server default top_k=32 gives), with no tie at the top-k
boundary. Reported, not asserted: (a) unset top_k: the host draws from the whole vocabulary (after min_p), the device
from the 32 best candidates; (b) ties at the k-th value (frequent with bf16 logits): vLLM keeps every token tied with
the k-th value, the device sampler keeps exactly k (pre-existing ttnn.sampling behaviour, unchanged by min_p/grammar).
"""
from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import torch
from vllm.v1.sample.logits_processor.builtin import MinPLogitsProcessor
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

from stub_adapter import device_candidates, unpack_bitmask_row

V = 262144
TOL = 2e-6


def host_distribution(logits, temp, top_k, top_p, min_p, allowed):
    x = logits.float().clone().unsqueeze(0)
    if allowed is not None:
        x = x.masked_fill(~allowed.unsqueeze(0), float("-inf"))  # vLLM apply_grammar_bitmask
    if temp == 0:
        d = torch.zeros(V)
        d[int(x.argmax())] = 1.0
        return d
    x = x / temp  # Sampler.apply_temperature
    if min_p > 0:  # MinPLogitsProcessor.apply (state set directly; same arithmetic)
        proc = MinPLogitsProcessor.__new__(MinPLogitsProcessor)
        proc.min_p_count = 1
        proc.min_p = torch.tensor([[min_p]], dtype=torch.float32)
        x = proc.apply(x)
    k = None if not top_k or top_k >= V else torch.tensor([top_k])
    p = None if top_p >= 1.0 else torch.tensor([top_p], dtype=torch.float32)
    x = apply_top_k_top_p(x, k, p)
    return torch.softmax(x, -1)[0]


def device_distribution(logits, temp, top_k, top_p, min_p, allowed):
    idx, probs = device_candidates(logits, temp, top_k, top_p, min_p, allowed)
    d = torch.zeros(V)
    d[idx] = probs
    return d


def tie_at_boundary(logits, top_k, allowed):
    """Any tied value among the k+1 best allowed candidates (decides which tokens a top-k or top-p cut keeps)."""
    x = logits.float() if allowed is None else logits.float().masked_fill(~allowed, float("-inf"))
    k = top_k if 1 <= top_k <= 32 else 32
    v = torch.topk(x, k + 1).values
    v = v[torch.isfinite(v)]
    return bool((v[1:] == v[:-1]).any())


def random_logits(g, kind, bf16=True):
    x = torch.randn(V, generator=g) * 2.0
    if kind == "peaked":  # a few strong candidates (typical decode step)
        top = torch.randint(0, V, (8,), generator=g)
        x[top] += torch.linspace(14, 6, 8)
    elif kind == "flat":  # many near-equal candidates: min_p survivors exceed 32
        top = torch.randint(0, V, (200,), generator=g)
        x[top] += 12 + torch.rand(200, generator=g)
    if bf16:
        x = x.to(torch.bfloat16).float()  # device logits are bf16
    return x


def random_bitmask(g, density):
    words = (V + 31) // 32
    allowed = torch.rand(V, generator=g) < density
    allowed[int(torch.randint(0, V, (1,), generator=g))] = True
    bits = allowed.reshape(words, 32).to(torch.int64) << torch.arange(32)
    packed = bits.sum(-1)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed


def main():
    g = torch.Generator().manual_seed(1234)
    rows, worst_must, n_must, beyond, ties = [], 0.0, 0, [], []
    for case in range(800):
        kind = ["peaked", "flat", "plain"][case % 3]
        bf16 = case >= 400
        logits = random_logits(g, kind, bf16)
        temp = [0.0, 0.6, 1.0, 1.3][case % 4]
        top_k = [1, 5, 20, 32, 0][(case // 4) % 5]  # 0 = unset (vocab)
        top_p = [1.0, 0.9, 0.5][(case // 20) % 3]
        min_p = [0.0, 0.005, 0.05, 0.2][(case // 60) % 4]
        mask = random_bitmask(g, [1.0, 0.5, 0.01][(case // 7) % 3]) if case % 2 else None
        allowed = unpack_bitmask_row(mask, V) if mask is not None else None
        h = host_distribution(logits, temp, top_k, top_p, min_p, allowed)
        d = device_distribution(logits, temp, top_k, top_p, min_p, allowed)
        tv = 0.5 * float((h - d).abs().sum())
        # must match: greedy, or an explicit top_k <= 32 (the server-default top_k=32 case included)
        must = temp == 0 or 1 <= top_k <= 32
        if must and temp != 0 and tie_at_boundary(logits, top_k, allowed):
            ties.append((kind, top_k, tv))
        elif must:
            n_must += 1
            worst_must = max(worst_must, tv)
        else:
            beyond.append((kind, min_p, top_p, tv))
        rows.append(dict(kind=kind, bf16=bf16, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p, mask=mask is not None,
                         tv=tv, must=must and not (temp != 0 and tie_at_boundary(logits, top_k, allowed))))
    print(f"cases that must match (greedy or top_k<=32, no boundary tie): {n_must}, worst total variation "
          f"{worst_must:.2e} (tol {TOL})")
    if ties:
        tvs = [t[2] for t in ties]
        print(f"ties among the top-(k+1) candidates (bf16 logits; vLLM keeps all tokens tied with the k-th, device exactly k; top-p tie order): n={len(ties)} "
              f"mean TV {sum(tvs)/len(tvs):.3e} max {max(tvs):.3e}")
    by = {}
    for kind, mp, tp, tv in beyond:
        by.setdefault((kind, mp), []).append(tv)
    print("unset top_k (host: whole vocab, device: top-32 candidates); total variation = host mass the device cannot draw:")
    for (kind, mp), tvs in sorted(by.items()):
        print(f"  logits={kind:6s} min_p={mp:<6} n={len(tvs):3d} mean {sum(tvs)/len(tvs):.3e} max {max(tvs):.3e}")
    if worst_must > TOL:
        bad = [r for r in rows if r["must"] and r["tv"] > TOL]
        print("MISMATCH", bad[:5])
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
