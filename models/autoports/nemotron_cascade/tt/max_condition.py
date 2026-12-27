# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe conditioning and quantization of K in isolated FP32 attention replays."""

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


def round_bf(x):
    return x.bfloat16().float()


def retention(snapshot, other):
    # The two goldens must use the same text prefix.
    total = 0
    for layer in [5, 12, 19, 26, 33, 42]:
        captures = [load(root / f"attn-{layer}.pt") for root in (snapshot, other)]
        for name in ("k", "v"):
            rows = [logical(data[name], data["table"].view(-1)[:256].long()) for data in captures]
            assert rows[0].shape == rows[1].shape == (2, 32768, 128)
            if not torch.equal(rows[0].view(torch.int16), rows[1].view(torch.int16)):
                raise ValueError(f"Layer {layer} {name} mismatch between long and max prefix")
            total += rows[0].numel() * rows[0].element_size()
    print(json.dumps(dict(matching_prefix_bytes=total)), flush=True)


def probe(snapshot, checkpoint, layer, center, positions):
    now = time.monotonic()
    cols = [1428, 2550]
    data = load(snapshot / f"attn-{layer}.pt")
    prior = load(snapshot / f"residual-{layer-1}.pt")
    first = int(data["start"])
    end = first + len(prior)
    table = data["table"].reshape(-1)[: end // 128].long()
    k, v = [logical(data[key], table) for key in ("k", "v")]
    norm_weight, qw, kw, vw, ow = weights(checkpoint, layer)
    norm = F.rms_norm(prior.float(), (2688,), norm_weight, 1e-5)
    rounded = round_bf(norm)
    pos = torch.tensor(positions)
    row = pos - first
    pre = row < data["qkv"].shape[1]
    q = round_bf(F.linear(rounded[row], qw)).reshape(-1, 32, 128)
    q[pre] = query_rows(data["qkv"][:, row[pre]])
    q = torch.stack([q, F.linear(norm[row], qw).reshape(-1, 32, 128)])
    old, stats = sdpa(q, k, v, torch.full_like(pos, first - 1), first, 16384)
    peak, logp = stats[..., 0], stats[..., 1].log()
    local_v = v[:, first:]

    def project(ks, values=local_v, path=0):
        # Compare each suffix against its own fixed FP32 replay of the older
        # cache. The local path tests the same queries with only suffix keys.
        paths = slice(path, path + 1)
        local, stats = sdpa(q[paths], ks, values, row, 0, 16384)
        # Subtract potentially large, shared score offsets before adding
        # the small log-denominator corrections for each partition.
        delta = (stats[..., 0] - peak[paths]) + (logp[paths] - stats[..., 1].log())
        mass = delta.sigmoid().unsqueeze(-1)
        mixed = torch.lerp(old[paths], local, mass)
        return tuple(F.linear(y[0].flatten(1), ow) for y in (mixed, local))

    full = F.linear(norm, kw)
    low = F.linear(rounded, kw)

    def split(keys):
        return keys.reshape(-1, 2, 128).transpose(0, 1)

    truth = project(split(full))
    old_k = k[:, first:].transpose(0, 1).flatten(1).float()
    captured = project(split(old_k))[0]
    # The measured output retains mixer/O and estimated decode Q effects.
    # Replacing only its K contribution is a local sensitivity estimate.
    actual = load(snapshot / f"residual-{layer}.pt")[row]
    ref_all = prior[row] + project(split(full), split(F.linear(norm, vw)), 1)[0]
    out = {}

    def record(label, keys):
        err = compare(keys, full)
        a, b = project(split(keys))

        def rel(x, y):
            return [(x - y).norm().item(), (x - y).norm().item() / max(y.norm().item(), 1e-8), compare(x, y)["worst"]]

        change = compare(a - captured + ref_all, ref_all)
        out[label] = dict(
            k=err["rel"],
            effect=change["rel"],
            worst_effect=change["worst"],
            mixed=rel(a, truth[0]),
            local=rel(b, truth[1]),
            hidden=rel(a + prior[row], truth[0] + prior[row]),
            measured_effect=rel(actual + (a - captured), ref_all),
        )

    record("measured", old_k)
    record("fp32_k", full)
    record("rounded", round_bf(low))
    record("fp32_input", round_bf(full))
    record("fp32_output", low)
    for mode in ("pair", "all"):
        c = center.clone()
        if mode == "pair":
            c.zero_()
            idx = [1428, 2550]
            c[idx] = center[idx]
        offset = F.linear(c, kw)
        centered = F.linear(round_bf(norm - c), kw)
        record(mode, round_bf(centered) + offset)
        if mode == "pair":
            residue = rounded.clone()
            columns = [*range(44 * 32, 45 * 32), *range(79 * 32, 80 * 32)]
            residue[:, columns] += round_bf(norm[:, columns] - rounded[:, columns])
            record(mode + "_residual", round_bf(F.linear(residue, kw)))
        record(mode + "_input", round_bf(full - offset) + offset)
        record(mode + "_output", centered + offset)
        record(mode + "_offset", round_bf(low - offset) + offset)
    print(
        json.dumps(
            dict(
                layer=layer,
                positions=positions,
                centers=center[cols].tolist(),
                medians=norm[:, cols].median(0).values.tolist(),
                sec=time.monotonic() - now,
                measures=out,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("center", type=Path)
    parser.add_argument("positions", type=int, nargs="+")
    parser.add_argument("--compare-prefix", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[5, 12, 19, 26, 33, 42])
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        if args.compare_prefix:
            retention(args.snapshot, args.compare_prefix)
        centers = load(args.center)
        for layer in args.layers:
            probe(args.snapshot, args.weights, layer, centers[layer], args.positions)
