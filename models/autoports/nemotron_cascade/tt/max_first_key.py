# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure inherited and local error in layer 5 K,V over the full context."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__:
    from .max_attention import compare, load, logical, query_rows, sdpa, weights
else:
    from max_attention import compare, load, logical, query_rows, sdpa, weights


def bf(x):
    return x.bfloat16().float()


def audit(snapshot, exact, checkpoint, positions):
    now = time.monotonic()
    data = load(snapshot / "attn-5.pt")
    first = int(data["start"])
    before = load(snapshot / "residual-4.pt")
    after = load(snapshot / "residual-5.pt")
    x = load(exact / "full4.pt")
    n = len(x)
    assert x.shape == (1048576, 2688) and len(before) + first == n
    k, v = [load(exact / f"{name}5.pt").transpose(0, 1) for name in ("k", "v")]
    dtype = torch.float32
    assert k.shape == v.shape == (2, n, 128) and k.dtype == v.dtype == x.dtype == dtype
    table = data["table"].reshape(-1)[: n // 128].long()
    real_k, real_v = [logical(data[key], table) for key in ("k", "v")]
    gamma, qw, kw, vw, ow = weights(checkpoint, 5)
    pos = torch.tensor(positions)
    offsets = pos - first
    assert offsets.min() >= 0 and offsets.max() < len(before)

    def norm(t):
        return F.rms_norm(t, (2688,), gamma, 1e-5)

    def projected(z, w):
        return F.linear(z, w).view(-1, 2, 128).transpose(0, 1)

    exact_q = F.linear(norm(x[pos]), qw).view(-1, 32, 128)
    local_q = F.linear(norm(before[offsets]), qw).view(-1, 32, 128)
    measured_q = bf(F.linear(bf(norm(before[offsets])), qw)).view(-1, 32, 128)
    pref = offsets < data["qkv"].shape[1]
    measured_q[pref] = query_rows(data["qkv"][:, offsets[pref]])
    print(
        json.dumps(
            dict(
                input=compare(before, x[first:]),
                query=compare(measured_q, exact_q),
                inherited_query=compare(local_q, exact_q),
                local_query=compare(measured_q, local_q),
            )
        ),
        flush=True,
    )
    rounded_k, rounded_v = [torch.empty_like(t) for t in (real_k, real_v)]
    for start in range(0, n, 8192):
        sl = slice(start, start + 8192)
        z = bf(norm(x[sl]))
        rounded_k[:, sl] = projected(z, kw)
        rounded_v[:, sl] = projected(z, vw)
    for label, truth, live, ctrl, w in (("k", k, real_k, rounded_k, kw), ("v", v, real_v, rounded_v, vw)):
        local = projected(norm(before), w)
        tail = truth[:, first:]

        def metrics(a, b):
            return compare(a.transpose(0, 1), b.transpose(0, 1))

        print(
            json.dumps(
                dict(
                    field=label,
                    rows=len(before),
                    total=metrics(live[:, first:], tail),
                    inherited=metrics(local, tail),
                    local=metrics(live[:, first:], local),
                    suffix_rounded=metrics(ctrl[:, first:], tail),
                )
            ),
            flush=True,
        )
        for name, test in (("actual", live), ("projected_bf", ctrl)):
            # Stream rows without allocating a second full FP32 cache.
            num = den = 0.0
            bulk = []
            maximum = 0.0
            worst = 0
            for start in range(0, n, 8192):
                sl = slice(start, start + 8192)
                ref = truth[:, sl]
                err = (test[:, sl].float() - ref).square().sum((0, 2))
                norm2 = ref.square().sum((0, 2))
                score = err / norm2.clamp_min(1e-30)
                if float(score.max()) > maximum:
                    maximum = float(score.max())
                    worst = int(score.argmax()) + start
                num += float(err.sum())
                den += float(norm2.sum())
                bulk.append(float(err.sum() / norm2.sum()) ** 0.5)
            print(
                json.dumps(
                    dict(
                        field=label,
                        case=name,
                        relative=(num / den) ** 0.5,
                        worst=maximum**0.5,
                        worst_position=worst,
                        max_block=max(bulk),
                        last_block=bulk[-1],
                    )
                ),
                flush=True,
            )

    def project(q, key, val):
        mixed, _ = sdpa(q, key, val, pos, first, 16384)
        return F.linear(mixed.flatten(2), ow)

    base = project(exact_q.unsqueeze(0), k, v)[0]
    expected = x[pos] + base

    def show(label, update):
        print(
            json.dumps(
                dict(
                    path=label,
                    elapsed=time.monotonic() - now,
                    update=compare(update, base),
                    output=compare(x[pos] + update, expected),
                    actual_input=compare(before[offsets] + update, expected),
                )
            ),
            flush=True,
        )

    show("measured", after[offsets] - before[offsets])
    show("projected_bf_kv", project(exact_q.unsqueeze(0), rounded_k, rounded_v)[0])
    show("actual_k", project(exact_q.unsqueeze(0), real_k, v)[0])
    show("actual_v", project(exact_q.unsqueeze(0), k, real_v)[0])
    paths = project(torch.stack((exact_q, local_q, measured_q)), real_k, real_v)
    for label, path in zip(("actual_kv", "actual_kv_local_q", "actual_qkv"), paths, strict=True):
        show(label, path)
    if (exact / "5.pt").exists():
        ref = load(exact / "5.pt")
        live = pos >= n - len(ref)
        torch.testing.assert_close(expected[live], ref[pos[live] - n + len(ref)], atol=5e-5, rtol=2e-5)
        print("Agreed with direct CPU attention", int(live.sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("exact", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--positions", type=int, nargs="+", default=[1032192, 1048191, 1048192, 1048437, 1048575])
    args = p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        audit(args.snapshot, args.exact, args.checkpoint, args.positions)
