# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate Q,K,V storage precision at fixed FP32 agent histories."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__:
    from .max_attention import load, weights
else:
    from max_attention import load, weights


def split(x):
    h = x.bfloat16().float()
    return h, (x - h).bfloat16().float()


def run(a, index):
    incoming = load(a.teacher / f"{index-1}.pt")
    truth = load(a.teacher / f"{index}.pt")
    assert incoming.shape == truth.shape == (1024, 2688)
    positions = torch.tensor(a.positions)
    x = incoming[positions]
    gain, qw, kw, vw, ow = weights(a.weights, index)
    norm = F.rms_norm(incoming, (2688,), gain, 1e-5)
    q = F.linear(norm[positions], qw).reshape(len(x), 2, 16, 128)
    k, v = [F.linear(norm, w).view(len(incoming), 2, 128).transpose(0, 1) for w in (kw, vw)]
    qh, ql = split(q)
    kh, kl = split(k)
    vh, vl = split(v)

    def scores(q, k):
        return torch.einsum("pghd,gtd->pght", q, k)

    def project(z, v):
        mask = torch.arange(len(incoming))[None] > positions[:, None]
        p = (z * (128**-0.5)).masked_fill(mask[:, None, None], -torch.inf).softmax(-1)
        m = torch.einsum("pght,gtd->pghd", p, v)
        return F.linear(m.flatten(1), ow)

    def rel(d, t):
        return d.norm(dim=-1) / t.norm(dim=-1)

    ideal_scores = scores(q, k)
    target = project(ideal_scores, v)
    post = truth[positions]
    replay = rel(target - (post - x), target)
    assert replay.max() < 0.001
    out = {}
    q_fix = scores(qh, kh) + scores(ql, kh)
    key_fix = q_fix + scores(qh, kl)
    both = key_fix + scores(ql, kl)
    for label, raw, values in (
        ("K only rounded", scores(q, kh), v),
        ("V only rounded", ideal_scores, vh),
        ("rounded KV", scores(q, kh), vh),
        ("split Q", q_fix, vh),
        ("split Q + K", key_fix, vh),
        ("split Q + K + V", key_fix, vh + vl),
        ("all products", both, vh + vl),
    ):
        delta = project(raw, values) - target
        err = rel(delta, target)
        out[label] = dict(update=float(err.mean()), post=float(rel(delta, post).mean()), worst=float(err.max()))
    print(json.dumps(dict(layer=index, replay=float(replay.max()), data=out)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[5, 12, 19, 26, 33, 42])
    p.add_argument("--positions", type=int, nargs="+", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        for index in args.layers:
            run(args, index)
