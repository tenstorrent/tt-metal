# SPDX-License-Identifier: Apache-2.0
"""Compare conservative early score bounds on captured Q8 sparse indexing windows.

Excludes the new rows and truncates up to 31 keys per shard. The thresholds
come only from disjoint subsets of legal keys. Counts ignore later local list
compaction and are estimates, not predictions of layer runtime.
"""
import argparse
from pathlib import Path

import torch


def edge(x):
    # Ascending uint32 order, then use the lower edge of the five-bit
    # mantissa bin (with the extra refinement allowance).
    values = x.contiguous().view(torch.int32).long()
    sign = values >= 0
    keys = torch.where(sign, values + (1 << 31), ~values)
    anchor = torch.where(sign, 11872, 3488)
    digit = ((keys >> 18) - anchor).clamp(0, 1023)
    lo = torch.where(digit == 0, sign.long() << 31, (anchor + digit) << 18)
    guarded = (lo - 8193).clamp_min(0)
    raw = torch.where(guarded >= 1 << 31, guarded - (1 << 31), ~guarded).int().view(torch.float32)
    return torch.where(guarded > 0, raw, -torch.inf)


def measure(c, row, n):
    length = c["prefix"] // (6 * 32) * 32
    k = c["keys"][: 6 * length].float()
    q = c["iq"][row : row + n].float()
    w = c["mix"][row : row + n].float()
    y = (q.view(-1, 128) @ k.T).relu_().view(n, 4, 6, length)
    scores = (y * w[:, :, None, None]).sum(1)
    steps = [0, 2048, 8192, 32768, 131072, length]
    assert length > steps[-2]
    qs = scores.view(n, 6, -1, 4, 8).amax(-1)
    maxima = qs.view(n, 6, -1, 2, 2).amax(-2).flatten(-2)

    def cutoff(x):
        # Real combiner requires 96 replacement candidates and caps
        # each shard at TOP. Hard cap only when each has >2048.
        if x.shape[-1] > 2048:
            x = x.topk(2048, 2, sorted=False).values
        return edge(x.flatten(1).topk(2144, 1, sorted=False).values.amin(1))

    no_bound = torch.full((n,), -torch.inf)
    optimum = edge(scores.flatten(1).topk(2048, 1, sorted=False).values.amin(1))
    chronological = {start: cutoff(scores[:, :, :start]) if start else no_bound for start in steps[:-1]}
    pilots = {
        "control": None,
        "tail12": scores[:, -1, -12288:].reshape(n, 6, 2048),
        "tail6": scores[:, -1, -6144:].reshape(n, 6, 1024),
        "hybrid": torch.cat([scores[:, :, :1024], scores[:, -1, -6144:].reshape(n, 6, 1024)], 2),
        "across": scores[:, :, -2048:],
        "tail3": scores[:, -1, -3072:].reshape(n, 6, 512),
    }
    # Each of the last r pilot readers samples the final true shard.
    # Only its best 2048 keys count toward the replacement guarantee.
    for r in (2, 3, 4, 5):
        tail = scores[:, -1:, -2048 * r :].topk(2048, 2, sorted=False).values
        for pos, side in (("early", scores[:, : 6 - r, :2048]), ("late", scores[:, 5 - (6 - r) : 5, -2048:])):
            pilots[f"{pos}{r}"] = torch.cat((side, tail), 1)
    for name, sample in pilots.items():
        # Replace the first quantile pass and discard the pilot scores.
        # All real IDs are collected chronologically, including these keys.
        bound = cutoff(sample) if sample is not None else no_bound
        counts = torch.zeros(n, 6, dtype=torch.int64)
        reads = torch.zeros_like(counts)
        heavy = torch.zeros_like(counts)
        if sample is not None:
            counts += sample.shape[2]
            reads += sample.shape[2] // 16
        for start, end in zip(steps, steps[1:]):
            if start != 2048 or sample is None:
                bound = torch.maximum(bound, chronological[start])
            assert (bound <= optimum).all()
            passed = (scores[:, :, start:end] > bound[:, None, None]).sum(2)
            counts += passed
            heavy += passed > 2048
            reads += (maxima[:, :, start // 16 : end // 16] > bound[:, None, None]).sum(2)
        yield name, torch.stack([counts.sum(1), reads.sum(1), heavy.sum(1), counts.amax(1)], 1)


def check_reserve():
    # Five samples may all belong to one 2048-entry local list.
    # With 2144 recent high scores and no other winners, the
    # uncapped count can wrongly discard all 96 replacements.
    top, reserve = 2048, 96
    other = torch.arange(top + 1)[:, None]
    recent = torch.arange(5 * top + 1)[None, :]
    nominal = other + recent >= top + reserve
    safe = other + recent.clamp_max(top) >= top + reserve
    assert nominal[0, 2144] and not safe[0, 2144]
    assert torch.equal(nominal & (other >= reserve), safe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--rows", type=int, default=32)
    args = p.parse_args()
    assert 8 <= args.rows <= 512 and not args.rows % 8
    torch.set_num_threads(4)
    check_reserve()
    totals = {}
    for path in sorted(args.capture.glob("capture_*.pt")):
        c = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        results = {}
        for r in range(0, args.rows, 8):
            for name, counters in measure(c, r, 8):
                results.setdefault(name, []).append(counters)
        for name, counters in results.items():
            value = torch.cat(counters).float().mean(0)
            totals.setdefault(name, []).append(value)
            print(c["layer"], name, value.tolist(), flush=True)
    assert len(totals) == 14
    for name, values in totals.items():
        print("mean", name, torch.stack(values).mean(0).tolist())


if __name__ == "__main__":
    main()
