# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Rebuild client timings and delivered rates from the original vLLM stream times."""

import argparse
import json
import math
from pathlib import Path

from ..gates import phase, revision
from ..results import table
from ..roofline import SPEC, observed_storage
from ..stages import read
from .measure import summarize
from .summary import report, wave
from .union_report import report as routes


def f(x):
    return "—" if x is None else f"{x:.3f}"


def entries(path):
    boundary = phase(path.parent, path.stem)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for k in ("host", "steps"):
        assert sum(t[k] for t in rows if "error" not in t) == boundary["test_" + k]
    for t in rows:
        if "error" in t:
            continue
        requests = t["rows"]
        active = requests[: t["clients"]]
        stats = summarize(active)
        wave(requests)
        for key, value in stats.items():
            assert t[key] == value, (path, t["name"], key)
        assert all(r["requested"] == len(r["tokens"]) for r in requests)
        assert not t["preemptions"] or t["preemptions"] > 0
    return rows


def expected(mode):
    if mode == "point":
        return []
    limit = 1048576
    labels = []
    for b in SPEC["batch_sizes"]:
        lengths = set(SPEC["prefill_lengths"])
        if b == 1:
            lengths |= {2048, 8192}
            lengths.remove(128)
        for n in sorted(lengths):
            if n == limit and mode == "quick-sweep":
                continue
            labels.append((f"B{b}-P{n}", b, n, 128))
            if n == limit:
                labels.append((f"B{b}-P{limit-128}-near-limit", b, limit - 128, 128))
                if b == 1:
                    labels.append((f"B1-P{limit-1}-one-output", 1, limit - 1, 1))
    return labels


def mixed(path):
    items = entries(path)
    assert [r["name"] for r in items] == ["mixed", "mixed-stagger"]
    rows = []
    for record in items:
        *old, new = record["rows"]
        assert len(old) == record["active_on_arrival"] == 16
        assert new["prompt"] == 32768 and new["requested"] == 128
        arrival = new["start"]
        first = new["times"][0]
        released = min(r["times"][-1] for r in old)
        assert all(r["times"][0] <= arrival < r["times"][-1] for r in old)
        assert released < first
        rates = []
        for r in old:
            end = min(first, r["times"][-1])
            rates.append(sum(released < t <= end for t in r["times"]) / (end - released) if end > released else None)
        assert record["tps_while_prompt_pending_after_finish"] == rates
        live = [x for x in rates if x is not None]
        assert summarize([new]) == record["arrival"]
        rows.append(
            (
                record["name"],
                f(record["tps_per_user"]),
                f(record["tps_total"]),
                f(record["min_tps"]),
                len(live),
                f(min(live, default=None)),
                f(released - arrival),
                f(first - released),
                f(first - arrival),
                f(record["arrival"]["tps_per_user"]),
                f'{record["host"]}/{record["steps"]}',
            )
        )
    table(
        [
            "Mixed arrivals",
            "Original t/s/user",
            "Total t/s",
            "Slowest",
            "Still active",
            "Minimum during prefill",
            "Queue to first finish s",
            "Remainder s",
            "Incoming TTFT s",
            "Incoming t/s",
            "Host steps",
        ],
        rows,
    )


def engine_rates(cases):
    """Expose the effect of SSE coalescing without changing client time measurements."""
    groups = [("128x128", cases[1:6])] + [(t["name"], [t]) for t in cases[6:] if "error" not in t]
    rows = []
    for name, trials in groups:
        clients = [row for t in trials for row in t["rows"]]
        n = len(clients)
        count = sum(len(c["tokens"]) - 1 for c in clients)
        duplicates = sum(len(c["times"]) - len(set(c["times"])) for c in clients)
        user_s = sum(c["times"][-1] - c["times"][0] for c in clients)
        wall_s = sum(t["wall_s"] for t in trials)
        assert sum(t["time_to_first_token_seconds_count"] for t in trials) == n
        ttft = 1000 * sum(t["time_to_first_token_seconds_sum"] for t in trials) / n
        first = 1000 * sum(c["times"][0] - c["start"] for c in clients) / n
        server_s = sum(t["request_decode_time_seconds_sum"] for t in trials)
        if count:
            assert sum(t["request_decode_time_seconds_count"] for t in trials) == n and server_s > 0
        rows.append(
            (
                name,
                f(ttft),
                f(first - ttft),
                f(server_s * 1000 / n),
                f(user_s * 1000 / n),
                f(count / server_s if count else None),
                f((count + n) / wall_s),
                duplicates,
            )
        )
    table(
        [
            "Offered wave",
            "vLLM TTFT ms",
            "Extra to client ms",
            "vLLM decode ms",
            "HTTP decode ms",
            "vLLM t/s/user",
            "Total incl. prefill t/s",
            "Coalesced IDs",
        ],
        rows,
    )
    print(
        "\nvLLM times are request means from the server histograms. Its per-user rate divides all "
        "inter-token intervals by summed request decode time. Total including prefill uses all output "
        "tokens and elapsed client wall time. Coalesced IDs share a receive timestamp with a previous "
        "ID on the same stream. Delayed delivery of early tokens can shorten the observed client decode "
        "interval and inflate rates based on it. A dash indicates no measurable interval."
    )


def grid(path, storage, mhz, log=None):
    mode = path.stem
    if mode not in ("point", "sweep", "quick-sweep"):
        raise ValueError(f"Unrecognized speed test {mode}")
    cases = entries(path)
    assert [r["name"] for r in cases[:6]] == ["warmup"] + 5 * ["128x128"]
    for (label, b, n, out), r in zip(expected(mode), cases[6:], strict=True):
        assert label == r["name"]
        if n + out > 1048576:
            assert r["limit"] == 1048576 and r["error"] == "prompt + 128 exceeds context"
        else:
            assert r["clients"] == len(r["rows"]) == b
            assert all((c["prompt"], c["requested"]) == (n, out) for c in r["rows"])
    data = list(report(path, storage, mhz, log))
    client = data[0]
    overall = data[-1]
    print(
        f'\n{mode}, {path.parent.name}. Host sampling {overall["host"]}/{overall["steps"]} steps '
        f'excluding warmup. Preemptions {overall["preemptions"]:.0f}.'
    )
    print(
        f'\n128/128 {client["tier"]}, {client["tps_ratio"]:.2%} of tier throughput ceiling and '
        f'{client["ttft_ratio"]:.2%} inverse latency ratio.'
    )
    first = summarize([r["rows"][0] for r in cases[1:6]])
    for k in ("tps_per_user", "ttft_ms"):
        assert math.isclose(client[k], first[k])
    if log:
        assert data[1]["weight_basis"] == "distinct experts per prompt"
        for key in ("weight_ms", "ttft_floor_ms", "ttft_share"):
            client[key] = data[1][key]
    latencies = [r["ttft_ms"] for r in cases[1:6]]
    client.update(
        ttft_min_ms=min(latencies),
        ttft_max_ms=max(latencies),
        min_tps=first["min_tps"],
        peak_decoding=1,
        active_tps_total=client["tps_total"],
    )
    metrics = [client] + [r for r in data if r["name"].startswith("B") and "error" not in r]
    rows = []
    for r in metrics:
        rows.append(
            (
                r["name"],
                f(r["ttft_ms"]),
                f(r["ttft_min_ms"]),
                f(r["ttft_max_ms"]),
                f(r["tps_per_user"]),
                f(r["min_tps"]),
                f(r["tps_total"]),
                f(r["active_tps_total"]),
                r["peak_decoding"],
                f'{r["host"]}/{r["steps"]}',
            )
        )
    table(
        [
            "Offered wave",
            "TTFT ms",
            "Min ms",
            "Max ms",
            "t/s/user",
            "Min t/s",
            "Total t/s",
            "Active total t/s",
            "Peak live",
            "Host steps",
        ],
        rows,
    )
    print(
        "\nTotal includes idle intervals between decode streams. Active total excludes those intervals. "
        "The 128/128 row pools five independent requests and their individual decode durations."
    )
    engine_rates(cases)
    if not log:
        print("\n128/128 weight floor assumes all experts pending the measured route replay.")
    else:
        print(f'\n128/128 averaged {data[1]["expert_mean"]:.4f} routed experts per layer.')
    table(
        ["Single client", "Weight ms", "FPU ms", "Step floor ms", "TTFT floor ms", "TTFT share", "Decode share"],
        [
            (
                r["name"],
                f(r["weight_ms"]),
                f(r["fpu_ms"]),
                f(r["step_floor_ms"]),
                f(r["ttft_floor_ms"]),
                f'{r["ttft_share"]:.2%}',
                f'{r["decode_share"]:.2%}' if "decode_share" in r else "—",
            )
            for r in metrics
            if "ttft_floor_ms" in r
        ],
    )
    if mode == "sweep":
        print(
            "\n1048576 input plus 128 output exceeds the total context limit for both requested waves. "
            "The near-limit rows use 1048448 plus 128. A single output has no inter-token interval."
        )
    if path.with_name("expert_unions.bin").exists():
        rows = []
        for s in routes(path, storage=storage):
            if s["name"] == "warmup" or not s["steps"]:
                continue
            rows.append(
                (
                    s["name"],
                    s["steps"],
                    s["active_tokens"],
                    s.get("extra_tokens", "—"),
                    f(s["mean_context"]),
                    f(s["mean_union_per_layer"]),
                    f(s["dram_step_ms"]),
                    f(s["tokens_per_second_limit"]),
                    f'{s["dram_to_active_time"]:.2%}' if "dram_to_active_time" in s else "—",
                )
            )
        table(
            [
                "Traffic",
                "Steps",
                "Dispatched IDs",
                "Extra",
                "Mean prefix",
                "Experts/layer",
                "Mean DRAM ms",
                "Peak total t/s",
                "Active share",
            ],
            rows,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="point.jsonl, quick-sweep.jsonl or sweep.jsonl")
    p.add_argument("--physical", type=Path, help="Same-revision matching physical route replay job.log")
    p.add_argument("--mixed", type=Path)
    args = p.parse_args()
    rev = revision(args.path.parent)
    if args.physical:
        assert revision(args.physical.parent) == rev
        (cfg,) = [r for r in read(args.physical) if "storage" in r]
    else:
        cfg = {"storage": observed_storage(args.path.parent), "mhz": 1350}
    grid(args.path, cfg["storage"], cfg["mhz"], args.physical)
    if args.mixed:
        assert revision(args.mixed.parent) == rev
        mixed(args.mixed)
