# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Decompose each observed first-token and decode interval in a profiled sweep.

Measured over the whole serving adapter, so intervals can include other
clients' work. These are wall times at the host, including overlapping submits.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from .step_timing import EVENT, prefill_intervals, read


def partition(prompt, decode, start, end):
    """Integrate two sets of overlapping spans inside a half-open interval."""
    assert start <= end
    elapsed = [0] * 4
    active = [0, 0]
    changes = []
    for kind, spans in enumerate((prompt, decode)):
        for a, b in spans:
            a = max(start, a)
            b = min(end, b)
            if a < b:
                changes.extend(((a, kind, 1), (b, kind, -1)))
    last = start
    for now, kind, delta in sorted(changes):
        elapsed[bool(active[0]) + 2 * bool(active[1])] += now - last
        active[kind] += delta
        last = now
    elapsed[0] += end - last
    assert active == [0, 0] and sum(elapsed) == end - start
    keys = ("uncovered", "prefill_only", "decode_only", "both")
    return {k: v / 1e6 for k, v in zip(keys, elapsed, strict=True)}


def metrics(trial):
    # vLLM counts each request independently. An active engine can
    # interleave other clients between chunks of a scheduled prompt.
    out = {}
    for stem, name in (
        ("time_to_first_token", "ttft"),
        ("request_prefill_time", "prefill"),
        ("request_queue_time", "queue"),
        ("request_decode_time", "decode"),
    ):
        count = trial.get(stem + "_seconds_count")
        if count == trial["clients"]:
            out[name] = trial[stem + "_seconds_sum"] * 1e3 / count
        else:
            out[name + "_count"] = count
    if "ttft" in out:
        out["client_minus_engine"] = trial["ttft_ms"] - out["ttft"]
        if "queue" in out and "prefill" in out:
            out["other_engine"] = out["ttft"] - out["queue"] - out["prefill"]
    return out


def average(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def waves(path, clients=False):
    log = path.parent / "step_timing.bin"
    prompts = list(prefill_intervals(log))
    steps = read(log)
    counts = [
        (t, n, finals, watched) for t, _, tag, n, finals, watched in EVENT.iter_unpack(log.read_bytes()) if tag == b"F"
    ]
    assert len(prompts) == len(counts)
    phases = [
        x
        for x in map(json.loads, (path.parent / "validation.jsonl").read_text().splitlines())
        if x["test"] == path.stem
    ]
    begin, end = phases
    assert begin["status"] is None and end["status"] == 0
    offset = begin["steps"]
    for trial in map(json.loads, path.read_text().splitlines()):
        if "error" in trial:
            continue
        rows = trial["rows"]
        assert len(rows) == trial["clients"]
        windows = [tuple(round(stamp * 1e9) for stamp in (r["start"], r["times"][0], r["times"][-1])) for r in rows]
        start = min(w[0] for w in windows)
        stop = max(w[2] for w in windows)
        selected = [i for i, (t, _) in enumerate(prompts) if start <= t <= stop]
        pre = [prompts[i] for i in selected]
        if "adapter_calls" in trial:
            assert len(pre) == trial["adapter_calls"]
        assert sum(counts[i][2] for i in selected) == len(rows)
        intermediate = sum(counts[i][1] - counts[i][2] for i in selected)
        observed = sum(counts[i][3] for i in selected)
        measured = [steps[offset + 1 + i] for i in range(trial["steps"])]
        offset += len(measured)
        assert sum(s["host"] for s in measured) == trial["host"]
        dec = [(s["begin"], s["ready"]) for s in measured]
        assert all(start <= a <= b for a, b in dec)
        ttft = [partition(pre, dec, a, b) for a, b, _ in windows]
        after = [partition(pre, dec, b, c) for _, b, c in windows]
        first = average(ttft)
        assert abs(sum(first.values()) - trial["ttft_ms"]) < 0.00001
        wave = partition(pre, dec, start, stop)
        assert abs(sum(wave.values()) * 0.001 - trial["wall_s"]) < 1e-7
        result = dict(
            name=trial["name"],
            clients=len(rows),
            unit="ms",
            prompts=len(pre),
            intermediate=intermediate,
            watched=observed,
            host=trial["host"],
            steps=trial["steps"],
            wave=wave,
            mean_first=first,
            mean_after_first=average(after),
            engine=metrics(trial),
        )
        if clients:
            result["first"] = ttft
            result["after_first"] = after
        yield result
    assert offset == end["steps"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--clients", action="store_true")
    args = parser.parse_args()
    for row in waves(args.sweep, args.clients):
        print(json.dumps(row))
