"""Time ways to assemble the gathered RoPE blocks into the [N, 128] tables (the trig itself is small)."""
import sys
import time

import torch
import torch.nn.functional as fn

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from scratch.rope_helper import pos

F, THETA, HEAD = int(sys.argv[1]), 10000.0, 128
torch.set_num_threads(int(sys.argv[2]))
p = pos(41, 79872)
W = 2 * F


def small(p):
    bits = p.to(torch.float32).view(torch.int32)
    out = []
    for axis in range(3):
        values, inv = torch.unique(bits[:, axis], return_inverse=True)
        only = torch.zeros(len(values), 3)
        only[:, axis] = values.view(torch.float32)
        c, s = pm.prepare_rope_tables(*pm.build_rope_tables(only, rope_freq_dim=F, rope_theta=THETA), HEAD)
        out.append((c, s, inv))
    return out


def v_cat(p):
    parts = small(p)
    n = len(p)
    cos = torch.cat(
        [c[:, W * a : W * (a + 1)].index_select(0, i) for a, (c, s, i) in enumerate(parts)]
        + [torch.ones(n, HEAD - 3 * W)],
        1,
    )
    sin = torch.cat(
        [s[:, W * a : W * (a + 1)].index_select(0, i) for a, (c, s, i) in enumerate(parts)]
        + [torch.zeros(n, HEAD - 3 * W)],
        1,
    )
    return cos, sin


def v_bag(p):
    parts = small(p)
    offs, idx, ct, st = 0, [], [], []
    for a, (c, s, i) in enumerate(parts):
        keep = torch.zeros(HEAD, dtype=torch.bool)
        keep[W * a : W * (a + 1)] = True
        if a == 0:
            keep[3 * W :] = True  # the constant tail rides with the first axis
        ct.append(c * keep)
        st.append(s * keep)
        idx.append(i + offs)
        offs += len(c)
    idx = torch.stack(idx, 1)
    return fn.embedding_bag(idx, torch.cat(ct), mode="sum"), fn.embedding_bag(idx, torch.cat(st), mode="sum")


def v_assign(p):
    parts = small(p)
    n = len(p)
    cos, sin = torch.ones(n, HEAD), torch.zeros(n, HEAD)
    for a, (c, s, i) in enumerate(parts):
        cos[:, W * a : W * (a + 1)] = c[:, W * a : W * (a + 1)].index_select(0, i)
        sin[:, W * a : W * (a + 1)] = s[:, W * a : W * (a + 1)].index_select(0, i)
    return cos, sin


def ref(p):
    return pm.prepare_rope_tables(*pm.build_rope_tables(p, rope_freq_dim=F, rope_theta=THETA), HEAD)


want = ref(p)
for name, f in (
    ("per-row", ref),
    ("small only", small),
    ("cat", v_cat),
    ("bag", v_bag),
    ("assign", v_assign),
    ("fill only", lambda p: (torch.ones(len(p), HEAD), torch.zeros(len(p), HEAD))),
):
    ts = []
    for _ in range(7):
        t = time.perf_counter()
        got = f(p)
        ts.append(time.perf_counter() - t)
    same = name in ("small only", "fill only") or all(
        torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(got, want)
    )
    print(f"F {F} threads {sys.argv[2]} {name}: min {min(ts):.4f} median {sorted(ts)[3]:.4f} bit-equal {same}")
