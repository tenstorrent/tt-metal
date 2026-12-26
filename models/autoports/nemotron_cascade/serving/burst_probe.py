# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare user-visible timing on fixed pairs and simultaneous long prompts."""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .measure import SERVED, counters, prompt, stream, submit, summarize

CASES = {
    "brief": [(257, 92), (24901, 73)],
    "medium": [(617, 157), (50173, 103)],
    "short-prompt": [(348, 128), (5166, 48)],
    "wave4": [(32768, 128)] * 4,
    "wave2": [(131072, 128)] * 2,
}


def pair(cases, seeds, name):
    (p, m), (q, n) = cases
    ready = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(stream, SERVED, p, m, first=ready, salt=name, draw_seed=seeds[0])
        if not ready.wait(30) or a.done():
            a.result()
            raise RuntimeError("Could not overlap incumbent and arriving prompt")
        b = pool.submit(stream, SERVED, q, n, salt=name, draw_seed=seeds[1])
        old, new = a.result(), b.result()
    assert old["times"][0] <= new["start"] < old["times"][-1]
    return [old, new]


def describe(item):
    rows = item["rows"]
    total = summarize(rows)
    detail = []
    for row in rows:
        r = summarize([row])
        detail.append([round(r["ttft_ms"], 2), round(r["tps_per_user"], 3)])
    print(
        item["name"],
        item["steps"],
        "steps",
        "wall",
        round(total["wall_s"], 4),
        "mean TTFT",
        round(total["ttft_ms"], 2),
        "tok/s/user",
        round(total["tps_per_user"], 3),
        "clients",
        detail,
        flush=True,
    )


def run(folder):
    with (folder / "burst.jsonl").open("x") as f:
        for j, (name, spec) in enumerate(CASES.items()):
            cases = [(prompt(n, 9311 + 40 * j + i), m) for i, (n, m) in enumerate(spec)]
            seeds = [2**58 + 31 * j + i for i in range(len(cases))]
            before = counters(folder)
            if name.startswith("wave"):
                rows = submit(SERVED, cases, salt=name, draw_seed=seeds)
            else:
                rows = pair(cases, seeds, name)
            after = counters(folder)
            item = dict(name=name, rows=rows, **{k: after[k] - v for k, v in before.items()})
            assert item["host"] == item["preemptions"] == 0
            assert all(r["cached"] in (0, None) for r in rows)
            print(json.dumps(item), file=f, flush=True)
            describe(item)


def compare(control, trial):
    def load(path):
        with (path / "burst.jsonl").open("rb") as f:
            return list(map(json.loads, f))

    n = 0
    for name, a, b in zip(CASES, load(control), load(trial), strict=True):
        assert a["name"] == b["name"] == name
        for (length, out), old, new in zip(CASES[name], a["rows"], b["rows"], strict=True):
            assert old["prompt"] == new["prompt"] == length
            assert len(old["tokens"]) == out and old["tokens"] == new["tokens"]
            n += out
        describe(a)
        describe(b)
    print(n, "generated token IDs exact")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("run").add_argument("directory", type=Path)
    compare_args = commands.add_parser("compare")
    compare_args.add_argument("control", type=Path)
    compare_args.add_argument("trial", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.directory)
    else:
        compare(args.control, args.trial)
