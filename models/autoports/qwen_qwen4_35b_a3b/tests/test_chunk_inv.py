# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Chunk invariance of the prefill: the same prompt prefilled in chunks of A and of B tokens (one process, weights
loaded once), every per-row intermediate Prefill records (rec) compared per layer in op order: rel diff, number of
differing rows, first differing row and its position in the A / B chunk. Exact math is chunk-invariant; a key
whose rows differ while its inputs do not names the op.
  SNAPSHOT=1 tools/devjob.sh chunk_inv 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_chunk_inv
"""

from __future__ import annotations

import argparse

import torch

from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

PROMPT = "/home/ubuntu/bringup/ref/accuracy_tt/p16_decbuild/long_B1.pt"


def flat(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, pre + k + ".")
        elif torch.is_tensor(v):
            yield pre + k, v


def rows(rec, L, N):
    """per-chunk dicts of layer L -> {key: [N, ...] float} (keys whose first dim is the chunk's row count)"""
    out = {}
    for d in rec[L]:
        n = None
        for k, v in flat(d):
            out.setdefault(k, []).append(v.float())
    res = {}
    for k, vs in out.items():
        t = torch.cat([v.reshape(v.shape[0], -1) for v in vs]) if all(v.dim() >= 1 for v in vs) else None
        if t is not None and t.shape[0] == N:
            res[k] = t
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--len", type=int, default=2048)
    ap.add_argument("--chunks", type=int, nargs=2, default=[512, 1024])
    ap.add_argument("--layers", type=int, default=2)
    a = ap.parse_args()
    N = a.len
    ids = torch.tensor(torch.load(PROMPT, map_location="cpu", weights_only=False)["token_ids"][:N])
    mesh = open_mesh()
    try:
        pf = PF.Prefill(mesh, layers=range(a.layers), head=True)  # head: the embedding table
        recs = []
        for ch in a.chunks:
            rec = {}
            pf.run(ids, chunk=ch, logits=False, rec=rec)
            recs.append(rec)
        A, B = a.chunks
        for L in range(a.layers):
            ra, rb = rows(recs[0], L, N), rows(recs[1], L, N)
            for k in ra:
                if k not in rb:
                    continue
                x, y = ra[k], rb[k]
                d = (x - y).abs().amax(1)
                bad = torch.nonzero(d > 0).flatten()
                r = float((x - y).norm() / max(float(y.norm()), 1e-30))
                s = f"L{L:02d} {k:28s} rel {r:.2e} rows differing {bad.numel():5d}/{N}"
                if bad.numel():
                    f = int(bad[0])
                    s += f" first {f} (pos in chunk {f % A} / {f % B}) max {float(d.max()):.2e}"
                print(s, flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
