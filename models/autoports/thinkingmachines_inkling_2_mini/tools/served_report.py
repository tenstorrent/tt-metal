# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Audit a cold 128-output sweep in the 48-plane mixed-cache configuration."""

import argparse
import json
import math
from ast import literal_eval
from pathlib import Path
from statistics import mean

from ..tt.roofline import FF, GBPS, VISITS, H, decode, fpu_s, prefill_macs

# Rounded effective / physical parameter counts from the pinned model card.
TOKENS_PER_SECOND = 4 * 560e9 / (2 * 5.4e9)
FIRST_MS = 1e3 * 2 * 26.4e9 / (4 * 560e9)
SHAPES = {(1, n) for n in (128, 2048, 4096, 8192, 32768, 1048448)}
SHAPES.update((16, n) for n in (128, 4096, 32768, 65408))


def floors(length):
    """Milliseconds at B1. Each 6-visit group has one global and five sliding KV banks."""
    opts = dict(scaled=True, float_ring=True, paired_visits=24)
    step = decode(1, length, **opts).total() / (GBPS * 1e6)
    weight_bytes = decode(1, 0, **opts).total() + (128 - 8) * 3 * H * FF * 2 * len(VISITS)
    fpu = 1e3 * fpu_s(prefill_macs(length).total(), 1350, 4)
    return step, step + max(fpu, weight_bytes / (GBPS * 1e6))


def tier(rate, ttft_ms):
    rate_fraction, time_multiple = rate / TOKENS_PER_SECOND, ttft_ms / FIRST_MS
    for label, rate_min, time_max in (("COMPLETE", 0.5, 2), ("FUNCTIONAL", 0.1, 10)):
        if rate_fraction >= rate_min and time_multiple <= time_max:
            return label
    return "Below FUNCTIONAL"


def audit(lines):
    trials = []
    results = {}
    row = engine = None
    for line in lines:
        if line.startswith("speed trial "):
            _, _, trial, _, batch, _, length, _, total, _, times = line.split(maxsplit=10)
            key = int(batch), int(length)
            samples = literal_eval(times)
            if trials and key != trials[-1][0] or row or int(trial) != len(trials):
                raise ValueError("Missing or out-of-order speed trial")
            if len(samples) != key[0] or not all(math.isfinite(t) and t > 0 for t in (*samples, float(total))):
                raise ValueError("Invalid client timing")
            trials.append((key, float(total), mean(samples)))
        elif line.startswith("served {"):
            if row:
                raise ValueError("Missing engine or sampling metrics")
            row = json.loads(line[7:])
            key = row["batch"], row["length"]
            if not trials or key != trials[0][0] or row["output"] != 128 or key in results:
                raise ValueError("Wrong served measurement")
            for field, expected in (
                ("ttft", mean(t[2] for t in trials)),
                ("total_including_prefill", mean(t[1] for t in trials)),
                ("total_decode", row["user"] * row["batch"]),
            ):
                if not math.isfinite(expected) or expected <= 0 or not math.isclose(row[field], expected):
                    raise ValueError(("Client total", field, row[field], expected))
        elif line.startswith("served engine "):
            _, _, b, n, payload = line.split(maxsplit=4)
            if not row or engine or (int(b), int(n)) != key:
                raise ValueError("Engine point out of order")
            engine = json.loads(payload)
        elif line.startswith("speed sampling "):
            _, _, b, n, data = line.split(maxsplit=4)
            if not row or not engine or (int(b), int(n)) != key:
                raise ValueError("Missing client or engine measurement")
            repeats = 3 if key == (1, 128) else 1
            if len(trials) != repeats:
                raise ValueError("Missing trial")
            samples = literal_eval(data)
            requests = key[0] * repeats
            if any(type(v) is not int or v < 0 for v in samples.values()):
                raise ValueError("Invalid worker counts")
            if samples["prefill_tokens"] != requests * key[1]:
                raise ValueError(("Unexpected worker prefill volume", key, samples))
            steps = sum(samples[k] for k in ("host", "filtered", "full"))
            if not 127 * repeats <= steps <= 128 * requests:
                raise ValueError("Wrong number of decode steps")
            for name, expected in (
                ("prompt_tokens_total", requests * key[1]),
                ("generation_tokens_total", requests * 128),
            ):
                if name in engine and engine[name] != expected:
                    raise ValueError((name, engine[name], expected))
            if not all(0 < engine[name] < math.inf for name in ("ttft", "tpot")):
                raise ValueError("Invalid engine latency")
            results[key] = (row, engine, samples["host"], steps)
            trials, row, engine = [], None, None
    if trials or row or engine or not results:
        raise ValueError("Incomplete sweep")
    return results


def render(results):
    print(
        "| Users | Input | TTFT s | Floor ms | Floor / TTFT | User t/s | Decode t/s | End-to-end t/s | Engine TTFT s | Engine ITL ms | Host steps | Preemptions |"
    )
    print("|---:|" + "---:|" * 11)
    for (batch, length), (r, e, host, steps) in results.items():
        _, first = floors(length)
        bounds = f"{first:.3f} | {first / (1000 * r['ttft']):.2%}" if batch == 1 else "— | —"
        print(
            f"| {batch} | {length} | {r['ttft']:.5f} | {bounds} | {r['user']:.2f} | {r['total_decode']:.2f} | "
            f"{r['total_including_prefill']:.2f} | {e['ttft']:.5f} | {e['tpot'] * 1000:.3f} | "
            f"{host}/{steps} | {e.get('num_preemptions_total', '—')} |"
        )
    host = sum(a for _, _, a, _ in results.values())
    steps = sum(b for _, _, _, b in results.values())
    print(f"\nHost sampling covered {host}/{steps} steps ({host / steps:.3%}).")
    if (1, 128) in results:
        r = results[1, 128][0]
        rate, first_ms = r["user"], 1000 * r["ttft"]
        step, first = floors(128)
        print(
            f"\n**{tier(rate, first_ms)}** at 128/128. "
            f"Decode {rate / TOKENS_PER_SECOND:.2%} of {TOKENS_PER_SECOND:.2f} t/s, TTFT {first_ms/FIRST_MS:.2f}× {FIRST_MS:.3f} ms. "
            f"FUNCTIONAL needs ≥{0.1*TOKENS_PER_SECOND:.2f} t/s and ≤{10*FIRST_MS:.2f} ms. "
            f"COMPLETE needs ≥{0.5*TOKENS_PER_SECOND:.2f} t/s and ≤{2*FIRST_MS:.2f} ms. "
            f"At 512 GB/s the {1000/rate:.3f} ms step reaches {rate*step/1000:.2%} of the bandwidth bound "
            f"({step:.3f} ms). The first-token floor of {first:.3f} ms is {first/first_ms:.2%} of observed TTFT."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--full", action="store_true", help="Require every release point in one sweep")
    args = parser.parse_args()
    with args.log.open() as stream:
        measurements = audit(stream)
    if args.full and SHAPES - measurements.keys():
        parser.error(f"Missing points {sorted(SHAPES - measurements.keys())}")
    render(measurements)
