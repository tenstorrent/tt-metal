# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Inkling TP4 lower bounds. Count logical, useful work, excluding padding and redundant reads."""

import argparse
from collections import Counter
from pathlib import Path

H, Q, K, REL, FF = 2304, 768, 256, 96, 288
EMBED_VOCAB, HEAD_VOCAB = 201024, 4 * 50016
VISITS = tuple(range(6)) + tuple(range(6, 18)) * 3 + tuple(range(18, 24))
GBPS = 512
FPU_CORES = 110


def weights(index, messages, expert_count, expert_bytes=2):
    """Per chip bytes. Head/inner TP, replicated controllers, router and residual state."""
    full = index % 6 == 5
    gains = (3 if full else 1) * H + H
    queries = ((3 if full else 1) * bool(index) + 1 + 4 * messages) * H
    return Counter(
        {
            "residual": 4 * (queries + gains),
            "controllers": int(messages) * 4 * (2 * H * 64 + 64 * 2 * H) * 2,
            "qkv_gate_rel_sink": 2 * H * (2 * Q + 2 * K + REL + 6 + 16 * full),
            "conv_clip_bias": 2 * (4 * 2 * K + Q + REL + 16 * 1024) + 4 * 4 * 2 * H,
            "output": 2 * Q * H,
            "router": 2 * H * 128 + 4 * 128,
            "gate_up": int(expert_bytes * 2 * expert_count * H * FF),
            "down": int(expert_bytes * expert_count * FF * H),
        }
    )


def decode(
    batch,
    context,
    routes=None,
    expert_bytes=2,
    *,
    scaled=False,
    paired_visits=0,
    float_ring=False,
    byte_kv=False,
    expanded_prefix=0,
):
    if batch < 1 or context < 0:
        raise ValueError("Invalid decode shape")
    if not 0 <= expanded_prefix <= paired_visits or (expanded_prefix and not byte_kv):
        raise ValueError("An expanded prefix must fit within the paired cache")
    if routes is None and batch != 1:
        raise ValueError("Supply measured routes for batched decode")
    if routes is not None and tuple(routes.shape) != (len(VISITS), batch, 8):
        raise ValueError("Expected expert ids [48, B, 8]")
    counts = Counter(embed=H * (2 * batch + 4), head=H * HEAD_VOCAB * 2 // 4, final=H * 8)
    for visit, index in enumerate(VISITS):
        n = 8 if routes is None else routes[visit].unique().numel()
        counts.update(weights(index, 18 <= visit < 42, n, expert_bytes))
        if scaled:
            # The scaled reader fetches the leading 16×16 FP32 face.
            counts["expert_scales"] += 1024
        full = index % 6 == 5
        cached = context if full else min(1023, context)
        counts["global_kv" if full else "local_kv"] += batch * cached * 2 * K * 2
        if visit < paired_visits:
            counts["low_kv"] += batch * cached * 2 * K * (1 if byte_kv and visit >= expanded_prefix else 2)
        counts["conv_history"] += batch * min(3, context) * (2 * K * (4 if float_ring else 2) + 2 * H * 4)
    return counts


def suffix_bytes(routes, start, *, scaled=False, paired_visits=0, float_ring=False, byte_kv=False, expanded_prefix=0):
    """One prefix read, one entry per prompt token and one copy per active expert.

    A sequence of rows in the same request shares the preceding KV, unlike
    independent decode users. New KV is generated in the chunk itself.
    """
    if routes.ndim != 3 or routes.shape[0] != len(VISITS) or routes.shape[-1] != 8:
        raise ValueError("Expected expert ids [48, rows, 8]")
    rows = routes.shape[1]
    if rows < 1 or routes.min() < 0 or routes.max() >= 128 or (routes.sort().values.diff(dim=-1) == 0).any():
        raise ValueError("Invalid suffix routes")
    count = decode(
        1,
        start,
        scaled=scaled,
        paired_visits=paired_visits,
        float_ring=float_ring,
        byte_kv=byte_kv,
        expanded_prefix=expanded_prefix,
    )
    count["embed"] += (rows - 1) * H * 2
    extra = sum(layer.unique().numel() - 8 for layer in routes)
    count["gate_up"] += extra * H * FF * 4
    count["down"] += extra * H * FF * 2
    return count


def prefill_macs(length, start=0):
    """Useful matmul MACs, causal. Layer K/V read distance includes the current token."""
    if length < 1 or start < 0:
        raise ValueError("Invalid prefill shape")

    def triangular(n):
        return n * (n + 1) // 2

    pairs = triangular(start + length) - triangular(start)
    window_pairs = pairs - triangular(max(0, start + length - 1024)) + triangular(max(0, start - 1024))
    mac = Counter(head=H * HEAD_VOCAB // 4)
    for visit, index in enumerate(VISITS):
        stats = weights(index, 18 <= visit < 42, 8)
        for stage in ("controllers", "qkv_gate_rel_sink", "output", "gate_up", "down"):
            mac[stage] += length * stats[stage] // 2
        mac["router"] += length * 128 * H
        mac["relative"] += length * REL * 1024
        full = index % 6 == 5
        mac["global_attn" if full else "local_attn"] += 2 * Q * (pairs if full else window_pairs)
    return mac


def fpu_s(macs, mhz, fidelity):
    return macs / (32**3) * (16 * fidelity) / (FPU_CORES * mhz * 1e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", type=Path)
    ap.add_argument("--mhz", type=int, required=True)
    ap.add_argument("--fidelity", type=int, choices=range(1, 5), default=4)
    args = ap.parse_args()
    routes = None
    if args.goldens:
        import torch

        routes = torch.stack(
            [
                torch.load(args.goldens / f"layer_{v:02}.pt", map_location="cpu", weights_only=True)["router_ids"]
                for v in range(48)
            ]
        )
    for b in (1, 16):
        if b > 1 and routes is None:
            continue
        for c in (128, 4096, 32768, 1048576):
            counts = decode(b, c, None if routes is None else routes[:, :b])
            print(
                f"B{b} {c} DRAM {counts.total()/GBPS/1e6:.4f} ms",
                {k: round(v / GBPS / 1000, 2) for k, v in counts.items()},
            )
    for n in (128, 2048, 4096, 8192, 32768, 1048576):
        mac = prefill_macs(n)
        print(n, "FPU seconds", round(fpu_s(mac.total(), args.mhz, args.fidelity), 6))
    print(
        "weight storage GiB per chip",
        (sum(weights(i, 6 <= i < 18, 128).total() for i in range(24)) + H * (EMBED_VOCAB + HEAD_VOCAB // 4) * 2)
        / 2**30,
    )


if __name__ == "__main__":
    main()
