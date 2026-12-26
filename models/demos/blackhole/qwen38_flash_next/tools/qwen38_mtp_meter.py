# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP pass clocks for measurement runs, off unless ``QWEN38_MEAS_MTP_PASS`` is set.

``1``: per pass, the host segments of the chain record, the pass wall (``mtp_step`` entry to return) and the session
gap before it. ``sync``: as ``1``, and every other pass synchronizes the device after each trace launch, so that
pass's launch segments are the traces' device times (the other passes stay pipelined and give the host segments).
Medians go to stderr as ``MTPMEAS`` lines every ``REPORT_EVERY`` passes per (context bucket, synced) key.
"""

from __future__ import annotations

import os
import statistics
import sys
import time

SWITCH = "QWEN38_MEAS_MTP_PASS"
MODES = ("", "0", "1", "sync")
REPORT_EVERY = 16
LONG_POSITION = 4096
ACTIVE = os.environ.get(SWITCH, "").strip() not in ("", "0")
# Sub-segments of the current pass (ns), added by the host code the pass calls; merged into the pass's sample.
SUBSEGMENTS: dict[str, int] = {}


class Qwen38MTPPassMeter:
    def __init__(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"{SWITCH} must be one of {MODES}, got {mode!r}")
        self.sync = mode == "sync"
        self.synced = False
        self.passes = 0
        self.entered_ns = 0
        self.returned_ns: int | None = None
        self.gap_ns: int | None = None
        self.samples: dict[tuple[str, bool], list[dict[str, float]]] = {}

    def reset(self) -> None:
        self.returned_ns, self.synced = None, False

    def begin(self) -> None:
        SUBSEGMENTS.clear()
        now = time.perf_counter_ns()
        self.gap_ns = None if self.returned_ns is None else now - self.returned_ns
        self.passes += 1
        self.synced = self.sync and self.passes % 2 == 0
        self.entered_ns = now

    def end(self, record) -> None:
        now = time.perf_counter_ns()
        self.returned_ns = now
        from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

        parts = (*record.segments_ns.items(), *SUBSEGMENTS.items(), *mtp_v2.MEAS_SUBSEGMENTS.items())
        sample = {name: ns / 1e6 for name, ns in parts}
        SUBSEGMENTS.clear()
        mtp_v2.MEAS_SUBSEGMENTS.clear()
        sample["pass"] = (now - self.entered_ns) / 1e6
        if self.gap_ns is not None:
            sample["gap"] = self.gap_ns / 1e6
        sample["tokens"] = float(record.accepted + 1)
        key = ("long" if record.position >= LONG_POSITION else "short", self.synced)
        samples = self.samples.setdefault(key, [])
        samples.append(sample)
        self.synced = False
        if len(samples) == REPORT_EVERY:
            self._report(key, samples)
            samples.clear()

    @staticmethod
    def _report(key: tuple[str, bool], samples: list[dict[str, float]]) -> None:
        names = sorted({name for sample in samples for name in sample})
        medians = " ".join(
            f"{name}={statistics.median(sample[name] for sample in samples if name in sample):.3f}" for name in names
        )
        print(
            f"MTPMEAS bucket={key[0]} synced={int(key[1])} n={len(samples)} ms {medians}", file=sys.stderr, flush=True
        )


# Per draft position, over the rows the acceptance evaluated: [rows, sum p(draft), sum max p, draft == target argmax,
# accepted]; cumulative per bucket, an ``MTPACC`` line every ACCEPT_REPORT_EVERY passes.
ACCEPT_STATS: dict[str, list[list[float]]] = {}
ACCEPT_PASSES: dict[str, int] = {}
ACCEPT_REPORT_EVERY = 64


def record_acceptance(position: int, accepted: int, probabilities, row_maxima, drafts, argmaxes) -> None:
    """One host-decided pass: ``probabilities[j]`` = p_j(d_{j+1}) of the evaluated rows, ``row_maxima[j]`` the row's
    largest kept probability (None when the row fell back), ``argmaxes[j]`` the target's argmax on row j."""

    bucket = "long" if position >= LONG_POSITION else "short"
    rows = ACCEPT_STATS.setdefault(bucket, [[0.0] * 5 for _ in drafts])
    for j, probability in enumerate(probabilities):
        if row_maxima[j] is None:
            continue
        stats = rows[j]
        stats[0] += 1
        stats[1] += probability
        stats[2] += row_maxima[j]
        stats[3] += float(drafts[j] == argmaxes[j])
        stats[4] += float(j < accepted)
    ACCEPT_PASSES[bucket] = ACCEPT_PASSES.get(bucket, 0) + 1
    if ACCEPT_PASSES[bucket] % ACCEPT_REPORT_EVERY == 0:
        parts = " ".join(
            f"d{j + 1}:n={int(n)},p_draft={sp / n:.4f},p_max={sm / n:.4f},argmax_agree={ag / n:.4f},accept={ac / n:.4f}"
            for j, (n, sp, sm, ag, ac) in enumerate(rows)
            if n
        )
        print(f"MTPACC bucket={bucket} passes={ACCEPT_PASSES[bucket]} {parts}", file=sys.stderr, flush=True)


def take_acceptance() -> str:
    """The per-position acceptance stats since the last call over every bucket (as an MTPACC line's fields); clears
    them."""

    merged: list[list[float]] = []
    for rows in ACCEPT_STATS.values():
        for j, stats in enumerate(rows):
            if j == len(merged):
                merged.append([0.0] * 5)
            merged[j] = [a + b for a, b in zip(merged[j], stats)]
    ACCEPT_STATS.clear()
    ACCEPT_PASSES.clear()
    return " ".join(
        f"d{j + 1}:n={int(n)},p_draft={sp / n:.4f},p_max={sm / n:.4f},argmax_agree={ag / n:.4f},accept={ac / n:.4f}"
        for j, (n, sp, sm, ag, ac) in enumerate(merged)
        if n
    )


def meter_from_environment() -> Qwen38MTPPassMeter | None:
    mode = os.environ.get(SWITCH, "").strip()
    return Qwen38MTPPassMeter(mode) if mode not in ("", "0") else None


DEVPROF_SWITCH = "QWEN38_MEAS_MTP_DEVPROF"
PROFILER_VARIABLES = (
    "TT_METAL_DEVICE_PROFILER",
    "TT_METAL_PROFILER_CPP_POST_PROCESS",
    "TTNN_OP_PROFILER",
    "TT_METAL_PROFILER_DIR",
    "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT",
    "TT_METAL_PROFILER_TRACE_TRACKING",
    "TT_METAL_PROFILER_MID_RUN_DUMP",
    "TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY",
)
DEVPROF_FIRST_PASS = 3  # the request's steps 3 and 4 (pipelined steady state) are profiled
DEVPROF_PASSES = 2
DEVPROF_REQUESTS_PER_BUCKET = 2


def devprof_requested(environ=os.environ) -> bool:
    return environ.get(DEVPROF_SWITCH, "") == "1"


DEVPROF_PROGRAM_SUPPORT_COUNT = "8000"  # two MTP passes (~2,500 programs each) between reads


def set_devprof_environment(argv=sys.argv, environ=os.environ) -> None:
    """``QWEN38_MEAS_MTP_DEVPROF=1`` on an MTP server whose launcher did not set the profiler variables: sets them
    before ttnn is imported, writing under the run directory (the launcher's TMPDIR is ``<run>/tmp``)."""

    if not devprof_requested(environ) or "--mtp" not in argv or environ.get("TT_METAL_DEVICE_PROFILER") is not None:
        return
    root = os.path.join(os.path.dirname(environ.get("TMPDIR", "/tmp").rstrip("/")), "devprof")
    os.makedirs(root, exist_ok=True)
    environ.update(
        TT_METAL_DEVICE_PROFILER="1",
        TT_METAL_PROFILER_CPP_POST_PROCESS="1",
        TT_METAL_PROFILER_TRACE_TRACKING="1",
        TT_METAL_PROFILER_MID_RUN_DUMP="1",
        TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY="1",
        TT_METAL_PROFILER_DIR=root,
        TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=DEVPROF_PROGRAM_SUPPORT_COUNT,
    )


def admit_devprof(mtp: bool, environ=os.environ) -> bool:
    """``QWEN38_MEAS_MTP_DEVPROF=1``: the profiler variables stay set for an MTP server on the first four devices
    (half 0) and are removed everywhere else, before the mesh opens. Returns whether this server profiles."""

    keep = mtp and environ.get("TT_VISIBLE_DEVICES", "").split(",")[0] == "0"
    if not keep:
        for name in PROFILER_VARIABLES:
            environ.pop(name, None)
    return keep


class Qwen38MTPDeviceProfile:
    """Device programs of the MTP traces over two steady-state passes per request, from the profiler's
    ``cpp_device_perf_report.csv``; one ``MTPPROF`` summary line per trace and one ``MTPPROG`` line per program
    (device 0, the newest replay of each trace) on stderr."""

    def __init__(self, read_profiler) -> None:
        self.read_profiler = read_profiler
        self.step = 0
        self.reports: dict[str, int] = {}
        self.window = False

    def request_started(self, mesh) -> None:
        self.step, self.window = 0, False
        self.read_profiler(mesh)

    def before_step(self, mesh, position: int) -> None:
        self.step += 1
        bucket = "long" if position >= LONG_POSITION else "short"
        if self.step == DEVPROF_FIRST_PASS and self.reports.get(bucket, 0) < DEVPROF_REQUESTS_PER_BUCKET:
            self.read_profiler(mesh)
            self.window = True

    def after_step(self, mesh, position: int, trace_names: dict[int, str]) -> None:
        if not self.window or self.step != DEVPROF_FIRST_PASS + DEVPROF_PASSES - 1:
            return
        self.window = False
        bucket = "long" if position >= LONG_POSITION else "short"
        self.reports[bucket] = self.reports.get(bucket, 0) + 1
        self.read_profiler(mesh)
        try:
            self._report(bucket, trace_names)
        except Exception as error:  # noqa: BLE001 - a measurement must not fail the request
            print(f"MTPPROF error {error!r}", file=sys.stderr, flush=True)

    @staticmethod
    def _report(bucket: str, trace_names: dict[int, str]) -> None:
        import csv
        from pathlib import Path

        root = Path(os.environ.get("TT_METAL_PROFILER_DIR", ""))
        paths = sorted(root.rglob("cpp_device_perf_report.csv")) if str(root) else []
        if not paths:
            print(f"MTPPROF error no cpp_device_perf_report.csv under {root}", file=sys.stderr, flush=True)
            return
        by_device: dict[str, dict[int, dict[int, list[dict[str, str]]]]] = {}
        seen_traces: dict[str, int] = {}
        seen_devices: dict[str, int] = {}
        total = 0
        with open(paths[-1], newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            for row in reader:
                total += 1
                trace = (row.get("METAL TRACE ID") or "").strip()
                device = (row.get("DEVICE ID") or "").strip()
                seen_traces[trace] = seen_traces.get(trace, 0) + 1
                seen_devices[device] = seen_devices.get(device, 0) + 1
                if not trace.isdigit():
                    continue
                session = int((row.get("METAL TRACE REPLAY SESSION ID") or "0").strip() or 0)
                by_device.setdefault(device, {}).setdefault(int(trace), {}).setdefault(session, []).append(row)
        rows = by_device[min(by_device, key=lambda d: (len(d), d))] if by_device else {}
        print(
            f"MTPPROF csv {paths[-1]} rows={total} devices={dict(sorted(seen_devices.items()))} "
            f"traces={dict(sorted(seen_traces.items(), key=lambda kv: -kv[1])[:24])} names={trace_names} "
            f"columns={[c for c in columns if 'CYCLE' in c or 'TRACE' in c or 'DURATION' in c]}",
            file=sys.stderr,
            flush=True,
        )
        for trace, sessions in sorted(rows.items()):
            name = trace_names.get(trace, f"trace{trace}")
            programs = sessions[max(sessions)]
            if len(programs) < 8:
                continue
            start_key = next((k for k in programs[0] if "KERNEL START" in k and "CYCLE" in k), None)
            end_key = next((k for k in programs[0] if "KERNEL END" in k and "CYCLE" in k), None)
            duration = lambda r: float(r.get("DEVICE KERNEL DURATION [ns]") or 0) / 1e3
            if start_key and end_key:
                programs.sort(key=lambda r: int(r[start_key] or 0))
                starts = [int(r[start_key] or 0) for r in programs]
                ends = [int(r[end_key] or 0) for r in programs]
                cycles = sum(e - s for s, e in zip(starts, ends))
                us_per_cycle = sum(duration(r) for r in programs) / cycles if cycles else 0.0
                span = (max(ends) - min(starts)) * us_per_cycle
                offsets = [(s - starts[0]) * us_per_cycle for s in starts]
            else:
                span, offsets = 0.0, [0.0] * len(programs)
            total = sum(duration(r) for r in programs)
            print(
                f"MTPPROF bucket={bucket} trace={name} id={trace} replays={len(sessions)} programs={len(programs)} "
                f"span_us={span:.1f} kernel_sum_us={total:.1f}",
                file=sys.stderr,
                flush=True,
            )
            for index, (row, offset) in enumerate(zip(programs, offsets)):
                op = (row.get("OP NAME") or "").strip().replace(" ", "_")[:48] or "-"
                print(
                    f"MTPPROG {bucket} {name} {index} {op} cores={row.get('CORE COUNT', '').strip()} "
                    f"us={duration(row):.2f} at={offset:.1f}",
                    file=sys.stderr,
                    flush=True,
                )
