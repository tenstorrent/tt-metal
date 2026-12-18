# SPDX-License-Identifier: Apache-2.0
"""Summarize the B1 sparse decode timing from tt.bench --profile N --dsa-timing.

The reader uses a dedicated NoC. Each of 64 workers holds a block of keys
and reads a group of 32 winners after the cross-chip merge. Use worker-local
time origins, so latest arrival estimates have program-start skew. The mean
intervals below separate pipeline work from time waiting at the next barrier.
"""
import argparse
from pathlib import Path

import torch


def summarize(raw):
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (8, 4, 88, 16) or len(raw) == 0:
        raise ValueError("Expected [samples,8,4,88,16] on the 1x4 mesh")
    counters = raw[..., :64, :].long()
    vc = counters[..., 15]
    if not ((vc & ~0x133) == 0x5A000000).all():
        raise ValueError("Missing or invalid index worker channel signature")
    if (counters[..., :15] < 0).any() or not torch.equal(counters[..., :6].sum(-1), counters[..., 6]):
        raise ValueError("Incomplete worker interval record")
    if not torch.equal(counters[..., 10:14].sum(-1), counters[..., 5]):
        raise ValueError("Attention intervals do not span the entire tail")
    if (counters[..., 14] > counters[..., 1]).any():
        raise ValueError("Score wait exceeds its enclosing scan")
    times = counters[..., :15].double() / 1350
    # Split the tail at observable completion events. The final intervals
    # include peer waits (e.g. the last QK publication gates softmax).
    cumulative = torch.cat((times[..., :5], times[..., 10:14]), -1).cumsum(-1)
    slowest = cumulative.amax(dim=(2, 3))
    stages = slowest.diff(dim=-1, prepend=torch.zeros_like(slowest[..., :1]))
    # Report NOC and channel separately: read requests with the same VC
    # on different networks need not compete for the same physical links.
    channel = 16 * (vc >> 8 & 1) + 4 * (vc >> 4 & 3) + (vc & 3)
    by_channel = {}
    for code in channel.unique().tolist():
        part = times[channel == code]
        by_channel[code // 16, code // 4 % 4, code % 4] = (
            len(part),
            part[:, 1].mean().item(),
            part[:, 14].mean().item(),
        )
    return {
        "arrival": stages.mean((0, 1)),
        "worker": times.mean((0, 1, 2, 3)),
        "layers": stages.mean(0),
        "channels": by_channel,
        "score_skew": (cumulative[..., 1].amax((2, 3)) - cumulative[..., 1].amin((2, 3))).mean().item(),
        "rank_skew": (cumulative[..., 2].amax(3).amax(2) - cumulative[..., 2].amax(3).amin(2)).mean().item(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--layers", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    for path in args.paths:
        stats = summarize(torch.load(path, map_location="cpu", weights_only=True))
        print(path)

        def row(name, x):
            print(name, " ".join(f"{v:.2f}" for v in x))

        print("Latest worker per stage, delta us. Projection, score, local, TP, merge, QK, probabilities, PV, output")
        row("mean", stats["arrival"])
        if args.layers:
            for i, line in enumerate(stats["layers"]):
                row(f"DSA {i}", line)
        row(
            "Worker mean through total, hist, refine, distribute, QK, probabilities, PV, output, score wait",
            stats["worker"],
        )
        print(f"Score completion spread {stats['score_skew']:.2f} us, local rank spread {stats['rank_skew']:.2f} us")
        for (noc, before, active), (n, scan, wait) in sorted(stats["channels"].items()):
            print(f"NoC {noc} VC {before}→{active} n={n} scan {scan:.2f} us, wait {wait:.2f} us")


if __name__ == "__main__":
    main()
