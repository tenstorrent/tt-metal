# SPDX-License-Identifier: Apache-2.0
"""Price a SWE replay from dispatches, holding out the last third by time order.

Use GPQA for coverage of narrow decode buckets. Only use SWE to time
prompt passes since GPQA uses packed prefill without snapshots.
"""

import argparse
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..tt.cache_size import BLOCK, same_trace

BUCKETS = (128, 512, 1024, 2048, 4096)
UNIT = 32768


def pieces(start, end, inline=False, sizes=BUCKETS):
    """Return physical trace sizes and positions, including page checkpoints."""
    if not 0 <= start < end or start % BLOCK:
        raise ValueError("Expected a nonempty fragment at a page boundary")
    boundary = end // BLOCK * BLOCK
    if not (inline and same_trace(start, end, boundary, sizes)) and start < boundary < end:
        yield next(n for n in sizes if n >= boundary - start), start
        start = boundary
    yield next(n for n in sizes if n >= end - start), start


def decode_row(step):
    lanes = step["active"]
    if not 1 <= lanes <= 16 or step["bucket"] != 1 << (lanes - 1).bit_length():
        raise ValueError("Expected a physical 1/2/4/8/16 decode trace")
    row = np.zeros(21)
    row[lanes - 1] = 1
    row[16 + (lanes - 1).bit_length()] = step["context_max"] / UNIT
    return row


def prompt_row(steps, inline=False):
    row = np.zeros(10)
    for step in steps:
        if step.get("replayed_generated"):
            raise ValueError("Exclude runs with teacher replay from calibration")
        for start, end in zip(step["starts"], step["ends"], strict=True):
            for size, pos in pieces(start, end, inline):
                k = BUCKETS.index(size)
                row[k] += 1
                row[k + 5] += pos / UNIT
    return row


def intervals(directory, partial=False, prompts=True):
    flags = json.loads((directory / "server.json").read_text())["flags"]
    if prompts and not all(f in flags for f in ("--prefix-consumed", "--prefill-4096", "--prefill-1024")):
        raise ValueError("Use the conversation profile for SWE calibration")
    inline = "--prefix-inline" in flags
    if not partial and not (directory / "accounting.json").is_file():
        raise ValueError("Expected a completed evaluation")
    window = deque(maxlen=5)
    pending = []
    decoded, prefilled = [], []
    with (directory / "steps.jsonl").open() as stream:
        for i, line in enumerate(stream):
            if partial and not line.endswith("\n"):
                break
            following = json.loads(line)
            if following["step"] == "decode" and following["host"]:
                raise ValueError("Unexpected host-sampled interval")
            if window:
                step = window[-1]
                if step["start_ns"] >= following["start_ns"]:
                    raise ValueError("Nonmonotonic dispatch start")
            window.append(following)
            if not i:
                continue
            if step["step"] == "prefill":
                if prompts:
                    pending.append(step)
                continue
            if pending:
                # A nonterminal chunk queues on CQ0. The next decode
                # submission returns before it completes. Include its
                # interval and subtract the fitted cost of one decode.
                flush = not any(pending[-1]["final"])
                stop = following if flush else step
                ms = (stop["start_ns"] - pending[0]["start_ns"]) * 1e-6
                if i > 20:
                    prefilled.append((i, prompt_row(pending, inline), ms, decode_row(step) if flush else None))
                pending.clear()
            elif (
                len(window) == 5
                and not step["reload"]
                and all(s["step"] == "decode" and s["active"] == step["active"] for s in window)
            ):
                decoded.append((i, decode_row(step), (following["start_ns"] - step["start_ns"]) * 1e-6))
    if not decoded:
        raise ValueError("No stable decode intervals")
    return decoded, prefilled, i


def tail_model(directory):
    # Almost all T128 passes accompany a larger trace, so they cannot
    # reliably be identified from total latency alone. Fix both parameters
    # with independent full-T128 probes. A short tail may use fewer experts.
    samples = {}
    with (directory / "output.log").open() as stream:
        for line in stream:
            if line.startswith("suffix "):
                row = json.loads(line[7:])
                if row["rows"] == 128:
                    samples[row["prefix"]] = row["seconds"] * 1000
    slope = (samples[28672] - samples[4096]) / 0.75
    return samples[4096] - slope / 8, slope


@dataclass(frozen=True)
class Fit:
    decode: list
    prompt: list

    def __post_init__(self):
        if (len(self.decode), len(self.prompt)) != (21, 10):
            raise ValueError("Wrong fit dimensions")
        if not all(np.isfinite(n) and n >= 0 for n in self.decode + self.prompt):
            raise ValueError("Invalid timing coefficient")

    def step(self, lanes, pos):
        return 1e-3 * (self.decode[lanes - 1] + self.decode[16 + (lanes - 1).bit_length()] * pos / UNIT)

    def trace(self, size, pos):
        k = BUCKETS.index(size)
        return 1e-3 * (self.prompt[k] + self.prompt[k + 5] * pos / UNIT)


def regress(rows, tail=None):
    x = np.stack([row[1] for row in rows])
    y = np.array([row[2] for row in rows])
    c = np.zeros(x.shape[1])
    free = np.ones(len(c), dtype=bool)
    if tail is not None:
        c[[0, 5]] = tail
        free[[0, 5]] = False
    solution, _, rank, _ = np.linalg.lstsq(x[:, free], y - x @ c, rcond=None)
    if rank != sum(free):
        raise ValueError("Insufficient dispatch coverage")
    c[free] = solution
    return c


def check(rows, coeff):
    measured = np.array([row[2] for row in rows])
    predicted = np.stack([row[1] for row in rows]) @ coeff
    return dict(
        intervals=len(rows),
        observed_s=measured.sum() / 1000,
        fitted_s=predicted.sum() / 1000,
        mae_ms=np.abs(predicted - measured).mean(),
        error_pct=100 * (predicted.sum() / measured.sum() - 1),
    )


def calibrate(swe, gpqa, suffix, *, partial=False):
    aux, _, _ = intervals(gpqa, prompts=False)
    decode, prefill, n = intervals(swe, partial=partial)
    tail = tail_model(suffix)

    def train(stop):
        d = regress(aux + [row for row in decode if row[0] <= stop])
        p = [(i, x, ms - (debit @ d if debit is not None else 0)) for i, x, ms, debit in prefill]
        t = regress([row for row in p if row[0] <= stop], tail)
        return Fit(d.tolist(), t.tolist()), p

    split = 2 * n // 3
    early, paid = train(split)
    test = dict(
        decode=check([row for row in decode if row[0] > split], early.decode),
        prefill=check([row for row in paid if row[0] > split], early.prompt),
    )
    fit, _ = train(n)
    return fit, test


def inline_bound(swe, fit, *, partial=False):
    """Remove only eligible 128-row traces at the actual recorded positions.

    This keeps the same arrival order and ignores any extra checkpoint
    work inside the longer trace, so it is an optimistic projection.
    """
    from collections import Counter

    totals = Counter()
    with (swe / "steps.jsonl").open() as stream:
        for line in stream:
            if partial and not line.endswith("\n"):
                break
            step = json.loads(line)
            if step["step"] != "prefill":
                continue
            if step.get("replayed_generated"):
                raise ValueError("Need exact replay starts for preempted calls")
            for start, end, final in zip(step["starts"], step["ends"], step["final"], strict=True):
                a, b = [list(pieces(start, end, enabled)) for enabled in (False, True)]
                totals["final_rows"] += final
                totals["fragment_rows"] += 1
                totals["split_passes"] += len(a)
                totals["split_s"] += sum(fit.trace(*x) for x in a)
                if a != b:
                    assert len(a) == 2 and a[:1] == b and a[-1][0] == 128
                    totals["eligible"] += 1
                    totals["eligible_final"] += final
                    totals["possible_s"] += fit.trace(*a[-1])
    return totals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("swe", "gpqa", "suffix"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--partial", action="store_true", help="Exploratory read of an ongoing SWE job")
    args = cli.parse_args()
    fit, holdout = calibrate(**vars(args))
    print(
        json.dumps(
            dict(
                jobs={k: v.name for k, v in vars(args).items() if isinstance(v, Path)},
                partial=args.partial,
                holdout=holdout,
                fit=asdict(fit),
                inline=inline_bound(args.swe, fit, partial=args.partial),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
