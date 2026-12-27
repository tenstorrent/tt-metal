# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reconcile eval periods, serving counters and actual per-layer decode route records."""

import argparse
import json
from pathlib import Path

from ..gates import revision
from ..results import table
from .union_report import describe, records


def measure(directory, storage=None):
    meta = json.loads((directory / "run.json").read_text())
    name = meta["suite"]
    assert meta["server_git"] == revision(directory.parent) and name == directory.name
    account = json.loads((directory / "accounting.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    begin, end = summary["period_ns"]
    steps = records(directory.parent, storage)
    active = [s for s in steps.values() if begin <= s["begin"] < end]
    a = account["activity"]
    assert len(active) == account["steps"] == summary["steps"] == a["decode_steps"]
    assert sum(s["host"] for s in active) == account["host_steps"] == summary["host_steps"] == a["host_sampled"]
    assert sum(s["active"] for s in active) == a["active_rows"]
    assert not a["missing_ready"]
    totals = describe([s for s in active if not s["host"]])
    return name, account, totals


def output(rows):
    speed, traffic, overhead = [], [], []
    for name, r, totals in rows:
        a = r["activity"]
        speed.append(
            (
                name,
                r["users"],
                f'{r["wall_seconds"]:.2f}',
                r["generation"],
                f'{1000 * r["mean_ttft_seconds"]:.2f}',
                f'{r["active_user_tps"]:.3f}',
                f'{r["active_total_tps"]:.3f}',
                f'{r["wall_per_slot_tps"]:.3f}',
                f'{r["wall_total_tps"]:.3f}',
                f'{r["host_steps"]}/{r["steps"]}',
            )
        )
        overhead.append(
            (
                name,
                r["prompts"],
                r["cached"],
                r["submitted_prompt_tokens"],
                r["excess_prompt_tokens"],
                r["prefill_counters"]["replayed_generated_tokens"],
                int(r["preemptions"]),
                f'{a["prefill_seconds"]:.3f}',
                f'{a["prefill_share"]:.3%}',
                f'{a["idle_seconds"]:.3f}',
                f'{a["host_gap_ms"]*1000:.3f}',
            )
        )
        if totals["steps"] == 0:
            continue
        elapsed = a["decode_with_gaps_seconds"] * 1000
        # No route record for host-sampled steps. Never impute their demand.
        matched = r["steps"] == totals["steps"]
        traffic.append(
            (
                name,
                totals["steps"],
                totals["active_tokens"],
                f'{totals["mean_context"]:.1f}',
                f'{totals["mean_union_per_layer"]:.2f}',
                f'{totals["dram_step_ms"]:.4f}',
                f'{elapsed / r["steps"]:.4f}' if matched else "—",
                f'{totals["dram_ms"]/elapsed:.3%}' if matched else "—",
                f'{totals["tokens_per_second_limit"]:.2f}',
            )
        )
    table(
        [
            "Eval",
            "Slots",
            "Wall s",
            "Generated",
            "TTFT ms",
            "Active t/s/user",
            "Active t/s",
            "Wall t/s/slot",
            "Wall t/s",
            "Host/steps",
        ],
        speed,
    )
    print(
        "\nActive user rate uses inter-token intervals. Active aggregate divides their count by the union of "
        "server decode intervals plus exposed gaps. Wall rates count all generated tokens including first tokens."
    )
    table(
        [
            "Eval",
            "Prompt",
            "Cache hits",
            "Submitted",
            "Excess",
            "Replayed",
            "Preemptions",
            "Prefill s",
            "Prefill share",
            "Idle s",
            "Gap µs/pair",
        ],
        overhead,
    )
    print(
        "\nPrefill share uses observed prefill and decode intervals. Idle is time outside either interval. "
        "The gap counts positive delays from a decode result becoming ready to the next submission starting, "
        "averaged over adjacent decode pairs including overlaps. Excess is submitted prompt tokens minus cache misses."
    )
    table(
        [
            "Eval",
            "Routed steps",
            "Live rows",
            "Avg KV/row",
            "Experts/layer",
            "Read floor ms",
            "Step ms",
            "DRAM",
            "Live rows/s ceiling",
        ],
        traffic,
    )
    print(
        "\nKV length is weighted by live rows. Expert count averages distinct routed experts per layer and step. "
        "The ceiling counts all dispatched live rows, including asynchronous steps whose output is discarded. "
        "Read floors use the loaded projection formats. Only fully observed periods get a DRAM percentage."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="Completed eval directories, e.g. SNAPSHOT/gpqa10")
    args = parser.parse_args()
    if len({revision(d.parent) for d in args.directories}) != 1:
        raise ValueError("Use a single build for this comparison")
    output(measure(d) for d in args.directories)
