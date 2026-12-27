# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hold the full measured cache fixed across query variants. Vary only the FP32 target."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__:
    from .attention_error import bf, split
    from .max_attention import compare, load, logical, sdpa, weights
else:
    from attention_error import bf, split
    from max_attention import compare, load, logical, sdpa, weights


def dither(values):
    # Treat the cache entry as a rounded BF16 measurement. Draw a candidate
    # high precision value uniformly from its BF16 nearest-round cell.
    result = torch.empty_like(values, dtype=torch.float32)
    for a, b in zip(values.split(16384, 1), result.split(16384, 1), strict=True):
        lo = torch.nextafter(a, torch.full_like(a, -torch.inf)).float()
        hi = torch.nextafter(a, torch.full_like(a, torch.inf)).float()
        b.copy_(torch.lerp(lo, hi, torch.rand_like(lo)).add_(a).mul_(0.5))
    return result


def run(args, index):
    t = time.monotonic()
    data = load(args.snapshot / f"attn-{index}.pt")
    prior = load(args.snapshot / f"residual-{index-1}.pt")
    first = int(data["start"])
    n = first + len(prior)
    pages = data["table"].flatten()[: n // 128].long()
    k, v = [logical(data[name], pages) for name in ("k", "v")]
    gamma, qw, _, _, ow = weights(args.weights, index)
    pos = torch.tensor(args.positions)
    x = prior[pos - first]

    def proj(z):
        return F.linear(z, qw).reshape(len(pos), 32, 128)

    def norm(y):
        return F.rms_norm(y, (2688,), gamma, 1e-5)

    if args.ideal:
        # Hold all earlier layers at their teacher outputs. Round only
        # stored K,V to isolate what split queries can gain given a
        # high-accuracy upstream residual and an unchanged cache format.
        x = load(args.exact / f"full{index-1}.pt")[pos]
        keys, values = [load(args.exact / f"{name}{index}.pt").transpose(0, 1) for name in ("k", "v")]
        k, v = [operand.bfloat16() for operand in (keys, values)]

    z = norm(x)
    q = proj(split(z))
    cases = ["raw", "compensated", "split_q", "reference_q"]
    queries = [bf(proj(bf(z))), bf(q), split(q), proj(z)]

    def mix(q, k, v):
        m, _ = sdpa(q, k, v, pos, first, 16384)
        return m.flatten(2)

    paths = mix(torch.stack(queries), k, v)

    def compare_target(target, skip, label):
        ref = F.linear(target, ow)
        results = {}
        for name, value in zip(cases, paths, strict=True):
            pred = F.linear(split(value), ow)
            results[name] = dict(
                update=compare(pred, ref)["rel"],
                hidden=compare(pred + skip, ref + skip)["rel"],
                overall=compare(pred + x, ref + skip)["rel"],
                worst=compare(pred + skip, ref + skip)["worst"],
            )
        print(
            json.dumps(dict(layer=index, source=label, time=time.monotonic() - t, rows=len(pos), results=results)),
            flush=True,
        )

    compare_target(paths[-1], x, "exact_live_cache")
    if args.ideal:
        compare_target(mix(queries[-1][None], keys, values)[0], x, "ideal_x_bf16_cache")
        return
    if args.exact and (args.exact / f"k{index}.pt").exists():
        source = load(args.exact / f"full{index-1}.pt")
        keys, values = [load(args.exact / f"{name}{index}.pt").transpose(0, 1) for name in ("k", "v")]
        ref_q = proj(norm(source[pos]))
        exact = mix(torch.stack((proj(z), ref_q)), keys, values)
        compare_target(exact[0], x, "inherited_cache")
        compare_target(exact[1], source[pos], "inherited_cache_and_x")
    if args.dither:
        for seed in args.dither:
            torch.manual_seed(seed)
            compare_target(mix(queries[-1][None], dither(k), dither(v))[0], x, f"uniform_bf16_cell_{seed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--exact", type=Path)
    p.add_argument("--ideal", action="store_true")
    p.add_argument("--positions", type=int, nargs="+", default=[1032192, 1048191, 1048192, 1048437, 1048575])
    p.add_argument("--layers", type=int, nargs="+", default=[5, 12, 19, 26, 33, 42])
    p.add_argument("--dither", type=int, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        for layer in args.layers:
            run(args, layer)
