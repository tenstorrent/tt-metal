# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check a saved adapter replay against the FP32-residual baseline bounds."""

import argparse
import json
from pathlib import Path

import torch

from .compare import compare

# Overall top-1 minimum, mean and p95 KL ceilings. The final short
# reasoning and maximum-context fixtures can have different content.
BOUNDS = {
    "short": (0.96, 0.010, 0.020),
    "agent": (0.975, 0.016, 0.020),
    "long": (0.975, 0.004, 0.002),
    "max": (0.96, 0.016, 0.020),
}


def check(name, result):
    top, mean, p95 = BOUNDS[name]
    metrics = result["overall"]
    buckets = result["buckets"]
    return (
        metrics["top1"] >= top
        and metrics["kl_mean"] <= mean
        and metrics["kl_p95"] <= p95
        and all(bucket["kl_p95"] <= 0.085 for bucket in buckets)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("saved", type=Path)
    parser.add_argument("--fixtures", nargs="+", choices=BOUNDS, default=list(BOUNDS))
    args = parser.parse_args()
    torch.set_num_threads(4)
    ok = True
    for name in args.fixtures:
        data = torch.load(args.reference / f"{name}.pt", weights_only=True, mmap=True)
        logits = torch.load(args.saved / f"{name}-cold.pt", weights_only=True, mmap=True)
        if name != "short":
            cached = torch.load(args.saved / f"{name}-cached.pt", weights_only=True, mmap=True)
            torch.testing.assert_close(logits, cached, rtol=0, atol=0)
        result = compare(logits, data, aggregate=True)
        passed = check(name, result)
        print(json.dumps(dict(fixture=name, passed=passed, **result)), flush=True)
        ok = ok and passed
    if not ok:
        raise SystemExit("Adapter accuracy outside bounds")


if __name__ == "__main__":
    main()
