# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check tests.real_history telemetry and tabulate per-chip DRAM gaps."""

import argparse
from ast import literal_eval
from math import isfinite
from pathlib import Path
from statistics import median

# Charge every weight or KV byte once, regardless of redundant physical reads.
GROUPS = (
    ("Block mixes + gates + QKV", "front qkv mlp layout", "residual controllers qkv_gate_rel_sink"),
    ("Attention + O", "kv_clip attention o", "conv_clip_bias local_kv global_kv low_kv output"),
    ("TP sums + conv", "submit sum_conv barrier sum_conv2", "conv_history"),
    ("Router + experts", "moe last_down", "router gate_up down expert_scales"),
    ("Tail + remaining", "", "embed final head"),
)


def parse(log):
    points = {}
    confirmed = set()
    for raw in log:
        if raw.startswith(("shared row exact ", "last row exact ")):
            confirmed.add(("terminal" if raw.startswith("last ") else "point", int(raw.split()[-1])))
        if not raw.startswith(("stages_ms ", "floor_ms ", "point ", "terminal ")):
            continue
        field, b, n, rest = raw.split(maxsplit=3)
        key = int(b), int(n)
        fields = points.setdefault(key, {})
        if field == "stages_ms" and not rest.startswith("all "):
            continue
        if field in fields:
            raise ValueError(("Duplicate", key, field))
        if field in ("stages_ms", "floor_ms"):
            fields[field] = literal_eval(rest.removeprefix("all "))
        else:
            label, ms, floor, bound, util, ratio, sample, data = rest.split(maxsplit=7)
            if (label, floor, util, sample) != ("ms", "floor", "util", "samples"):
                raise ValueError(rest)
            ms, bound, ratio = map(float, (ms, bound, ratio))
            samples = literal_eval(data)
            if len(samples) != 5 or any(not isfinite(x) or x <= 0 for x in samples) or median(samples) != ms:
                raise ValueError(("Timing samples", key))
            # Both times are rounded to 0.1 us, utilization to one millionth.
            if not 0 < ratio <= 1 or not 0 < bound or abs(ms * ratio - bound) > 0.0001 + ms * 5e-7:
                raise ValueError(("Utilization", key))
            fields[field] = (ms, bound, ratio)
    for (b, n), fields in points.items():
        field = "terminal" if n % 128 == 127 else "point"
        if (field, n) not in confirmed or set(fields) != {"stages_ms", "floor_ms", field}:
            raise ValueError(("Unconfirmed row or incomplete profile", b, n))
        for name, column in (("stages_ms", 1), ("floor_ms", 2)):
            expected = {k for g in GROUPS for k in g[column].split()}
            values = fields[name]
            if set(values) - expected or expected - values.keys() - {"low_kv", "expert_scales"}:
                raise ValueError(("Unknown stage or missing component", name, values.keys()))
            if not all(isfinite(x) and x >= 0 for x in values.values()):
                raise ValueError(("Invalid value", name, values))
        if abs(sum(fields["floor_ms"].values()) - fields[field][1]) > 0.00005 * (1 + len(fields["floor_ms"])):
            raise ValueError(("DRAM floor components", b, n))
    return points


def report(points, field):
    selected = sorted(key for key, v in points.items() if field in v)
    if not selected:
        raise ValueError("No " + field + " data")
    gaps = []
    yield "| Batch | Cached tokens | Step ms | DRAM ms | Utilization |"
    yield "|---:|---:|---:|---:|---:|"
    for b, n in selected:
        d = points[b, n]
        ms, bound, ratio = d[field]
        yield f"| {b} | {n:,} | {ms:.4f} | {bound:.4f} | {ratio:.2%} |"
        line = f"| {b} | {n:,} |"
        for _, stages, costs in GROUPS:
            measured = sum(d["stages_ms"][i] for i in stages.split()) if stages else ms - sum(d["stages_ms"].values())
            minimum = sum(d["floor_ms"].get(i, 0) for i in costs.split())
            line += f" {measured*1000:.0f} / {minimum*1000:.0f} / {(measured-minimum)*1000:.0f} |"
        gaps.append(line)
    yield ""
    yield "| Batch | Cached tokens | " + " | ".join(g[0] for g in GROUPS) + " |"
    yield "|" + "---:|" * (2 + len(GROUPS))
    yield from gaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--terminal", action="store_true", help="Show restored last rows instead of private new pages")
    args = parser.parse_args()
    with args.log.open() as f:
        print("\n".join(report(parse(f), "terminal" if args.terminal else "point")))
