# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cross-check profiled validation events, counters, and visible 128/128 intervals."""

import argparse
import json
import statistics
import struct
from collections import Counter
from pathlib import Path

from .step_timing import EVENT, PREFILL_COUNTS, UNION, prefill_intervals, read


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


def phase_windows(directory):
    """Independently recover every measured request window and its logical KV reads."""
    path = directory / "step_timing.bin"
    steps = read(path)
    unions = directory / "expert_unions.bin"
    contexts = {}
    if unions.exists():
        for i, context, *counts in UNION.iter_unpack(unions.read_bytes()):
            active = steps[i]["active"]
            assert i not in contexts and 1 <= active <= steps[i]["batch"]
            assert 0 <= context <= 1048576 * active
            assert all(6 <= n <= 6 * active for n in counts)
            contexts[i] = context
        assert set(contexts) == {i for i, s in steps.items() if not s["host"]}

    finishes = [(t, n, f, watch) for t, _, tag, n, f, watch in EVENT.iter_unpack(path.read_bytes()) if tag == b"F"]
    windows = []
    for (begin, complete), (end, batch, finals, watch) in zip(prefill_intervals(path), finishes, strict=True):
        assert begin <= end <= complete and finals <= batch
        assert not watch or finals < batch
        windows.append((begin, end, complete, batch, finals))
    with (directory / "validation.jsonl").open("rb") as f:
        phases = list(map(json.loads, f))
    for start, stop in zip(phases[::2], phases[1::2], strict=True):
        mode = start["test"]
        if mode not in ("point", "sweep", "quick-sweep", "cache", "packed", "probe", "mixed"):
            continue
        calls = [w for w in windows if start["perf_ns"] <= w[0] <= stop["perf_ns"]]
        assert all(w[2] <= stop["perf_ns"] for w in calls)
        prior = start["perf_ns"]
        offset = start["steps"]
        seen = delivered = restored = computed = context_sum = preemptions = 0
        with (directory / f"{mode}.jsonl").open("rb") as f:
            for trial in map(json.loads, f):
                if "error" in trial:
                    continue
                rows = trial["rows"]
                begin = round(1e9 * min(r["start"] for r in rows))
                assert prior <= begin
                count = trial["adapter_calls"]
                selected = calls[seen : seen + count]
                assert len(selected) == count
                assert all(begin <= w[0] for w in selected)
                assert trial["adapter_ns"] <= sum(end - b for b, end, *_ in selected)
                prompt_ready = sorted(end for _, end, _, _, finals in selected for _ in range(finals))
                assert trial["time_to_first_token_seconds_count"] == len(rows)
                first = sorted(round(1e9 * r["times"][0]) for r in rows)
                assert all(a <= b for a, b in zip(prompt_ready, first, strict=True))
                restored += sum(r["cached"] or 0 for r in rows)
                preemptions += trial["preemptions"]
                seen += count

                indices = range(offset + 1, offset + 1 + trial["steps"])
                active = [steps[i] for i in indices]
                assert all(begin <= s["begin"] <= s["ready"] <= stop["perf_ns"] for s in active)
                assert trial["host"] == sum(s["host"] for s in active)
                replies = sum(len(r["times"]) - 1 for r in rows)
                issued = sum(s["active"] for s in active)
                assert issued == replies, (mode, trial["name"], issued, replies)
                # A batch may report several rows at once and client threads
                # can run in a different order. At every arrival, at least that
                # many token results must already have reached the host.
                completed = sorted(s["ready"] for s in active for _ in range(s["active"]))
                received = sorted(round(1e9 * t) for r in rows for t in r["times"][1:])
                assert all(a <= b for a, b in zip(completed, received, strict=True))
                if contexts and not trial["host"]:
                    # Each request's decode starts at the full logical prompt
                    # length (even after a prefix hit). Its first sampled ID
                    # came from prefill. Add the remaining consecutive lengths.
                    expected = 0
                    for r in rows:
                        n = len(r["times"]) - 1
                        expected += n * r["prompt"] + n * (n - 1) // 2
                    assert expected == sum(contexts[i] for i in indices), (mode, trial["name"])
                    context_sum += expected
                delivered += replies
                computed += sum(r["prompt"] for r in rows)
                offset += trial["steps"]
                prior = max([w[2] for w in selected] + [s["ready"] for s in active])
        assert seen == len(calls) and offset == stop["steps"]
        yield dict(
            phase=mode,
            delivered_decode=delivered,
            calls=seen,
            preemptions=preemptions,
            intermediate=sum(n - f for _, _, _, n, f in calls),
            cached_tokens=restored,
            uncached_tokens=computed - restored,
            checked_kv_tokens=context_sum if contexts and not stop["test_host"] else None,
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
    parser.add_argument(
        "--reconcile", action="store_true", help="Check complete request windows against issued slots and KV contexts"
    )
    args = parser.parse_args()
    for rec in audit(args.directory):
        print(json.dumps(rec))
    if args.reconcile:
        for rec in phase_windows(args.directory):
            print(json.dumps(rec))
