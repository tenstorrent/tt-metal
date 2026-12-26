# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Runs benchmark_host_rdma_throughput at both fabric packet sizes and checks each case against the system's golden.

The golden, host_rdma_throughput_golden_<arch>_<cluster>.csv, has a row per case and packet size; checked cases must
stay within their row's tolerance_percent of it, either way. Updating writes 5% to every row: a row that needs more is
widened by hand, with the reason in the commit. The benchmark needs Blackhole with DRAM programmable cores (firmware bundle 19.12.0 or
later) and a second chip, and skips without them; HOST_RDMA_REQUIRE_RUN=1, as CI sets it, fails a skip or a system
without a golden.
- HOST_RDMA_UPDATE_GOLDEN=1: rewrite the golden from this run, after a change to the service.
- HOST_RDMA_RESULTS_DIR: check saved JSONs (host_rdma_throughput_<packet size>.json, as CI uploads them with its test
  reports) instead of running.
- HOST_RDMA_THROUGHPUT_BIN, HOST_RDMA_OUTPUT_DIR: another binary, or another directory than
  generated/host_rdma_throughput.
"""

import csv
import json
import math
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

import pytest

PACKET_SIZES = (4096, 8192)
REPETITIONS = 3
# What an updated golden gives every row: a checked case must stay within it, either way, so a change that makes the
# service faster updates the golden rather than widening the margin.
TOLERANCE_PERCENT = 5.0
# Reported, never checked: host posting depends on the host, calibration checks the timer, and with one credit the
# service's result switches between two regimes.
REPORT_ONLY = ("host/", "calibration/", "credit/d1/")
# What a golden row says about its case. A row whose parameters no longer match the run is stale.
GOLDEN_KEYS = [
    "case",
    "packet_size",
    "poster",
    "source",
    "request_bytes",
    "channels",
    "idle_channels",
    "depth",
    "in_flight",
    "batch",
    "credit_hold",
    "completion",
]
GOLDEN_FIELDS = GOLDEN_KEYS + ["bytes_per_cycle", "cycles_per_packet", "GB_s", "tolerance_percent"]


def tt_metal_home():
    return Path(os.environ.get("TT_METAL_HOME", Path.cwd())).resolve()


def results_for(packet_size):
    """The benchmark's JSON for this packet size: a saved one from HOST_RDMA_RESULTS_DIR, or a fresh run."""
    name = f"host_rdma_throughput_{packet_size}.json"
    saved = os.environ.get("HOST_RDMA_RESULTS_DIR")
    if saved:
        return Path(saved) / name
    home = tt_metal_home()
    out = Path(os.environ.get("HOST_RDMA_OUTPUT_DIR", home / "generated/host_rdma_throughput"))
    out.mkdir(parents=True, exist_ok=True)
    binary = os.environ.get(
        "HOST_RDMA_THROUGHPUT_BIN",
        home / "build/test/tt_metal/perf_microbenchmark/routing/benchmark_host_rdma_throughput",
    )
    command = [
        str(binary),
        f"--benchmark_repetitions={REPETITIONS}",
        "--benchmark_out_format=json",
        f"--benchmark_out={out / name}",
    ]
    env = dict(os.environ, HOST_RDMA_PACKET_PAYLOAD=str(packet_size), TT_METAL_DEVICE_PROFILER="0")
    completed = subprocess.run(command, cwd=home, env=env, check=False)
    assert completed.returncode == 0, f"benchmark_host_rdma_throughput failed with exit code {completed.returncode}"
    return out / name


def golden_path(context):
    return Path(__file__).with_name(f"host_rdma_throughput_golden_{context['arch']}_{context['cluster']}.csv")


def summarize(data):
    """Each case's parameters and its medians over the repetitions, in run order."""
    groups = defaultdict(list)
    for row in data["benchmarks"]:
        assert not row.get("error_occurred"), row
        if row["run_type"] == "iteration":
            groups[row["name"].split("/iterations:")[0].removeprefix("host_rdma/")].append(row)
    packet_size = int(data["context"]["packet_payload"])
    cases = {}
    for case, rows in groups.items():
        first = rows[0]
        indices = sorted(r["repetition_index"] for r in rows)
        assert first["repetitions"] >= REPETITIONS and indices == list(range(first["repetitions"])), case
        assert all(math.isfinite(r["elapsed_cycles"]) and r["elapsed_cycles"] > 0 for r in rows), case
        channels = int(first["sinks"])
        holds = [int(first[f"sink{i}_credit_hold"]) for i in range(channels)]
        cases[case] = dict(
            case=case,
            packet_size=packet_size,
            poster="host" if first["host_posted"] else "device",
            source="l1" if first["l1_source"] else "dram",
            request_bytes=int(first["request_bytes"]),
            channels=channels,
            idle_channels=int(first["idle_channels"]),
            depth=int(first["slot_depth"]),
            in_flight=int(first["outstanding"]),
            batch=int(first["batch"]),
            credit_hold="_".join(map(str, holds)) if any(holds) else "0",
            completion=("none", "batch", "request")[int(first["completion"])],
            bytes_per_cycle=median(r["bytes_per_cycle"] for r in rows),
            cycles_per_packet=median(r["cycles_per_packet"] for r in rows),
            GB_s=median(r["payload_GB_s"] for r in rows),
            tolerance_percent=TOLERANCE_PERCENT,
            elapsed_cycles=median(r["elapsed_cycles"] for r in rows),
            pause=int(first["delay_cycles"]),
        )
    return cases


def check_calibration(cases):
    """The poster pauses for a known number of cycles: the elapsed time must grow by that much."""
    pauses = {row["pause"]: row["elapsed_cycles"] for row in cases.values() if row["case"].startswith("calibration/")}
    assert sorted(pauses) == [1, 320001, 2000001], sorted(pauses)
    for pause, cycles in pauses.items():
        assert math.isclose(cycles - pauses[1], pause - 1, rel_tol=0.10), (pause, cycles - pauses[1])


def read_golden(path, packet_size):
    with path.open(newline="") as f:
        return {r["case"]: r for r in csv.DictReader(f) if int(r["packet_size"]) == packet_size}


def write_golden(path, cases, packet_size):
    """Replaces this packet size's rows and keeps the other's."""
    kept = []
    if path.exists():
        with path.open(newline="") as f:
            kept = [r for r in csv.DictReader(f) if int(r["packet_size"]) != packet_size]
    new = [
        {k: f"{row[k]:.6f}" if isinstance(row[k], float) else row[k] for k in GOLDEN_FIELDS} for row in cases.values()
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GOLDEN_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(kept + new, key=lambda r: int(r["packet_size"])))


def compare(cases, golden):
    """Marks each case against its golden row and returns what fails."""
    errors = [f"{case}: in the golden but not run" for case in golden.keys() - cases.keys()]
    for case, row in cases.items():
        reference = golden.get(case)
        if reference is None:
            row["status"] = "no golden"
            errors.append(f"{case}: no golden row")
            continue
        stale = [k for k in GOLDEN_KEYS if str(row[k]) != reference[k]]
        if stale:
            row["status"] = "stale golden"
            errors.append(f"{case}: the golden's {stale} no longer match the case")
            continue
        row["vs_golden"] = row["bytes_per_cycle"] / float(reference["bytes_per_cycle"])
        row["tolerance_percent"] = float(reference["tolerance_percent"])
        if case.startswith(REPORT_ONLY):
            row["status"] = "report"
        elif abs(row["vs_golden"] - 1) * 100 <= row["tolerance_percent"]:
            row["status"] = "pass"
        else:
            row["status"] = "fail"
            errors.append(
                f"{case}: {row['bytes_per_cycle']:.4f} B/cycle, {row['vs_golden']:.4f}x the golden "
                f"{float(reference['bytes_per_cycle']):.4f}, beyond its {row['tolerance_percent']:g}%"
            )
    return errors


def format_table(cases):
    lines = [f"{'case':34} {'cycles/packet':>13} {'B/cycle':>8} {'GB/s':>7} {'x golden':>8}  status"]
    for row in cases.values():
        ratio = f"{row['vs_golden']:8.4f}" if "vs_golden" in row else " " * 8
        lines.append(
            f"{row['case']:34} {row['cycles_per_packet']:13.1f} {row['bytes_per_cycle']:8.3f} {row['GB_s']:7.2f} "
            f"{ratio}  {row.get('status', 'report')}"
        )
    return "\n".join(lines)


@pytest.mark.parametrize("packet_size", PACKET_SIZES)
def test_host_rdma_throughput(packet_size):
    # CI requires a run and a golden: a skip there would pass with nothing measured.
    required = os.environ.get("HOST_RDMA_REQUIRE_RUN") == "1"
    results = results_for(packet_size)
    data = json.loads(results.read_text())
    context = data["context"]
    if context.get("host_rdma_skipped"):
        reason = f"The benchmark did not run: {context['host_rdma_skipped']}"
        assert not required, reason
        pytest.skip(reason)
    assert int(context["packet_payload"]) == packet_size
    cases = summarize(data)
    check_calibration(cases)

    golden = golden_path(context)
    errors = []
    if os.environ.get("HOST_RDMA_UPDATE_GOLDEN") == "1":
        write_golden(golden, cases, packet_size)
        for row in cases.values():
            row["status"] = "updated golden"
    elif golden.exists():
        errors = compare(cases, read_golden(golden, packet_size))
    else:
        assert not required, f"No golden for this system: {golden.name}"

    print(
        f"\nhost_rdma throughput, {packet_size} B packets, {context['cluster']}, router slots {context['router_slots']}:"
    )
    print(format_table(cases))
    with results.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GOLDEN_FIELDS + ["vs_golden", "status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cases.values())
    assert not errors, (
        f"{len(errors)} cases differ from {golden.name} beyond their tolerance; if the service changed, rerun with "
        "HOST_RDMA_UPDATE_GOLDEN=1:\n" + "\n".join(errors)
    )
