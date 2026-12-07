"""jw: compare gen_check.py runs against the exact one: KL(exact || variant) per position, top-1 agreement, NLL of the
real next token, and margin flips (positions where exact's top-1 changes). usage: gen_compare.py exact.pt v1.pt [v2.pt ...]"""
import sys

import torch

ex = torch.load(sys.argv[1])
E = ex["logp"].float()  # [B, T, V]
tok = ex["tokens"]
nxt = tok[:, 1:]
lo = 64  # skip the first positions (no context)


def nll(L):
    return -L[:, :-1].gather(-1, nxt.unsqueeze(-1)).squeeze(-1)[:, lo:].mean().item()


e_top = E.argmax(-1)
print(f"exact: NLL {nll(E):.4f} over {E.shape[0]}x{E.shape[1] - 1 - lo} positions")
for f in sys.argv[2:]:
    V = torch.load(f)
    L = V["logp"].float()
    kl = (E.exp() * (E - L)).sum(-1)[:, lo:]  # KL(exact || variant) per position
    agree = (L.argmax(-1) == e_top)[:, lo:].float().mean().item()
    print(f"{V['variant']:6s}: NLL {nll(L):.4f} | KL vs exact mean {kl.mean():.5f} median {kl.median():.5f} p99 {kl.quantile(0.99):.4f} "
          f"| top-1 agreement with exact {100 * agree:.2f}% ({int((1 - agree) * kl.numel())} of {kl.numel()} positions differ)")
