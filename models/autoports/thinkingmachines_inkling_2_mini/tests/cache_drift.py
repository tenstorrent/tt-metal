# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Separate FP32 attention drift from cache rounding and earlier layer errors."""

import argparse
from pathlib import Path

import torch

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.attention.packing import decode_half, half_rhs
from ..tt.decoder.variants import paired_visits


def load(p):
    return torch.load(p, weights_only=True, mmap=True, map_location="cpu")


def l2(x, y):
    return (x - y).norm() / y.norm().clamp_min(1e-12)


def attend(g, kv, proj, indices):
    # Only the keys and values preceding the suffix vary. Keep all new
    # projections and query-side data at their original FP32 values.
    past = len(kv[0])
    local = g["history_start"] > 0
    pos = torch.arange(-past, len(g["q"]))
    groups = g["q"].shape[1] // g["k"].shape[1]
    k = torch.cat((kv[0], g["k"])).transpose(0, 1)
    v = torch.cat((kv[1], g["v"])).transpose(0, 1)
    output = []
    mass = []
    for i in indices.split(16):
        q = g["q"][i].transpose(0, 1)
        heads, n, dim = q.shape
        scores = (q.reshape(-1, groups * n, dim) @ k.transpose(-1, -2)).reshape(heads, n, -1) * dim**-0.5
        dist = i[:, None] - pos
        width = proj.shape[1]
        recent = past - width + 1
        ix = dist[:, recent:]
        offsets = (g["rel"][i] @ proj).transpose(0, 1)
        bias = offsets.gather(-1, ix.clamp(0, width - 1).expand(heads, -1, -1))
        scores[:, :, recent:] += bias.masked_fill(ix >= width, 0)
        scores.masked_fill_(dist < 0, -torch.inf)
        if local:
            scores.masked_fill_(dist >= width, -torch.inf)
        prob = torch.cat((scores, g["sink"][i].T.unsqueeze(-1)), dim=-1).softmax(-1)[:, :, :-1]
        output.append((prob.reshape(-1, groups * n, len(pos)) @ v).reshape(heads, n, dim).transpose(0, 1))
        mass.append(prob[:, :, :past].sum(-1))
    return torch.cat(output), torch.cat(mass, dim=1).mean()


def analyze(root, trace, visits, stride):
    ckpt = Checkpoint(CHECKPOINT)
    t = load(trace / "trace.pt")
    half = "INKLING_FP16_KV" in t["variant"]
    states, outputs, ids = [torch.cat(parts, dim=1) for parts in zip(*t["samples"])]
    print("visit | K | V | attention | packing | history mass | residual | routes | output", flush=True)
    for i in visits:
        g = load(root / f"layer_{i:02d}.pt")
        assert g["start"] == t["length"]
        proj = ckpt.tensor(f'layers.{g["layer"]}.attn.rel_logits_proj.proj')
        stored = load(trace / f"kv_{i:02d}.pt")
        ref = torch.stack((g["history_k"], g["history_v"]))
        raw = stored[:, -ref.shape[1] :]
        paired = i < paired_visits(t["variant"])
        actual = decode_half(raw) if half and not paired else raw.float()
        if not torch.isfinite(actual).all():
            raise ValueError("Nonfinite history")
        ix = torch.arange(0, len(g["q"]), stride)
        orig, mass = attend(g, ref, proj, ix)
        assert l2(orig, g["context"][ix]) < 1e-5
        packed = half_rhs(ref).float() / 512 if half else ref.bfloat16().float()
        if paired:
            high = ref.bfloat16().float()
            packed = high + (ref - high).bfloat16().float()
        lower, _ = attend(g, packed, proj, ix)
        tt, _ = attend(g, actual, proj, ix)
        routes = (g["router_ids"].sort().values != ids[i].sort().values).any(-1)
        vals = [l2(actual[k], ref[k]) for k in range(2)]
        vals += [
            l2(tt, orig),
            l2(lower, orig),
            mass,
            l2(states[i], g["residual"]),
            routes.float().mean(),
            l2(outputs[i], g["output"]),
        ]
        print(i, *(round(float(x), 7) for x in vals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--visits", type=int, nargs="+", default=list(range(48)))
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    analyze(args.root, args.trace, args.visits, args.stride)
