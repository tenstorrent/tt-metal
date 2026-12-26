# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cross-check profiled validation events, counters, and visible 128/128 intervals."""

import argparse
import json
import statistics
import struct
from collections import Counter
from pathlib import Path

from .step_timing import EVENT, PREFILL_COUNTS, prefill_intervals, read


def phase_checks(directory, path, steps, events):
    phases = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines()]
    host, total = struct.unpack("<QQ", (directory / "sampling_counts.bin").read_bytes())
    assert list(steps) == list(range(1, total + 1))
    assert sum(x["host"] for x in steps.values()) == host
    seen = Counter(tag for _, _, tag, *_ in events)
    assert seen[b"H"] == host and seen[b"R"] == total
    assert seen[b"S"] == seen[b"Q"] == seen[b"D"] == total - host
    for number, s in steps.items():
        if s["host"]:
            assert s["begin"] <= s["ready"], number
        else:
            assert s["begin"] <= s["submitted"] <= s["enqueued"] <= s["ready"], number
    assert sum(1 for _ in prefill_intervals(path)) == seen[b"P"] == seen[b"F"]
    prefill = directory / "prefill_counts.bin"
    if prefill.exists():
        ph, pd, intermediate, tokens, recompute, restored = PREFILL_COUNTS.unpack(prefill.read_bytes())
        calls, _ = struct.unpack("<QQ", (directory / "prefill_timing.bin").read_bytes())
        assert calls == seen[b"P"]
        assert sum(final for _, _, tag, _, final, _ in events if tag == b"F") == ph + pd
        assert sum(n - final for _, _, tag, n, final, _ in events if tag == b"F") == intermediate
        yield dict(
            prompt_host=ph,
            prompt_device=pd,
            intermediate=intermediate,
            calls=calls,
            observed_async=seen[b"E"],
            computed=tokens,
            recomputed=recompute,
            restored=restored,
        )
    count = 0
    for begin, end in zip(phases[::2], phases[1::2], strict=True):
        assert begin["test"] == end["test"] and begin["status"] is None and end["status"] == 0
        assert begin["steps"] == count
        count = end["steps"]
        selected = [steps[i] for i in range(begin["steps"] + 1, count + 1)]
        assert len(selected) == end["test_steps"]
        assert all(begin["perf_ns"] <= s["begin"] <= s["ready"] <= end["perf_ns"] for s in selected)
        assert sum(s["host"] for s in selected) == end["test_host"] == end["host"] - begin["host"]
        yield dict(phase=begin["test"], steps=len(selected), host=end["test_host"], wall_s=end["elapsed_s"])
    assert count == total and phases[-1]["host"] == host


def point_checks(path, steps, events):
    trials = [r for r in map(json.loads, path.read_text().splitlines()) if r["name"] == "128x128"]
    assert len(trials) == 5
    times = []
    exposed = []
    reload_exposed = []
    lag = []
    for trial in trials:
        (row,) = trial["rows"]
        assert trial["steps"] == 127 and not trial["host"] and not trial["preemptions"]
        assert row["prompt"] == len(row["times"]) == len(row["tokens"]) == 128
        start = round(row["start"] * 1e9)
        first = round(row["times"][0] * 1e9)
        last = round(row["times"][-1] * 1e9)
        assert row["times"] == sorted(row["times"]) and row["cached"] in (0, None)
        (p, i, entry), (f, j, exit_tag) = [
            (t, k, tag) for t, k, tag, *_ in events if tag in (b"P", b"F") and start <= t <= first
        ]
        assert entry == b"P" and exit_tag == b"F"
        assert i == j and p <= f
        seq = [steps[k] for k in range(i, i + 127)]
        assert all(s["batch"] == s["active"] == 1 and not s["host"] for s in seq)
        assert f <= seq[0]["begin"] and seq[-1]["ready"] <= last
        for s, n in zip(seq[:-1], seq[1:], strict=True):
            exposed.append(max(0, n["begin"] - s["ready"]))
        reload_exposed.append(max(0, seq[1]["begin"] - seq[0]["ready"]))
        for stamp, s in zip(row["times"][1:], seq, strict=True):
            lag.append(round(stamp * 1e9) - s["ready"])
        assert abs(1e-6 * (first - start) - trial["ttft_ms"]) < 0.00001
        assert trial["time_to_first_token_seconds_count"] == trial["request_prefill_time_seconds_count"] == 1
        engine = 1e3 * trial["time_to_first_token_seconds_sum"]
        prefill = 1e3 * trial["request_prefill_time_seconds_sum"]
        queue = 1e3 * trial["request_queue_time_seconds_sum"]
        assert trial["adapter_calls"] == 1 and 0 < trial["adapter_ns"] <= f - p
        adapter = 1e-6 * trial["adapter_ns"]
        times.append(
            dict(
                ttft=trial["ttft_ms"],
                client_to_adapter=1e-6 * (p - start),
                adapter_events=1e-6 * (f - p),
                adapter_to_first=1e-6 * (first - f),
                adapter=adapter,
                other_prefill=prefill - adapter,
                queue=queue,
                other_engine=engine - prefill - queue,
                http_client=trial["ttft_ms"] - engine,
                interval=(last - first) * 1e-6 / 127,
                ready_interval=(seq[-1]["ready"] - seq[0]["ready"]) * 1e-6 / 126,
            )
        )
    assert min(lag) >= 0
    yield dict(
        phase="128x128",
        unit="ms",
        **{key: statistics.mean(t[key] for t in times) for key in times[0]},
        intervals=len(exposed),
        positive_gaps=sum(x > 0 for x in exposed),
        mean_gap=statistics.mean(exposed) * 1e-6,
        mean_first_gap=statistics.mean(reload_exposed) * 1e-6,
        ready_to_client_median=statistics.median(lag) * 1e-6,
        ready_to_client_max=max(lag) * 1e-6,
    )


def audit(directory):
    path = directory / "step_timing.bin"
    steps = read(path)
    events = list(EVENT.iter_unpack(path.read_bytes()))
    yield from phase_checks(directory, path, steps, events)
    for mode in ("point", "sweep", "quick-sweep"):
        trial = directory / f"{mode}.jsonl"
        if trial.exists():
            yield from point_checks(trial, steps, events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    for rec in audit(parser.parse_args().directory):
        print(json.dumps(rec))
