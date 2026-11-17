#!/usr/bin/env python3

# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import json
import sys
from math import nan
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from loguru import logger

try:
    from tt_llk_perf import metrics as _mc
    from tt_llk_perf import riscv_metrics as _riscv_metrics

    from tt_llk_perf import noc_counters as _noc_counters
    from tt_llk_perf import riscv_pmc as _riscv_pmc
    from tt_llk_perf import router_counters as _router_counters
    from tt_llk_perf.headers import counter_type_names, num_neos
except ModuleNotFoundError:
    # A source tree puts the repo root and tools/ on PYTHONPATH; the package lives under tt-llk.
    sys.path.append(str(Path(__file__).resolve().parents[2] / "tt_metal" / "tt-llk" / "tools" / "python"))
    from tt_llk_perf import metrics as _mc
    from tt_llk_perf import riscv_metrics as _riscv_metrics

    from tt_llk_perf import noc_counters as _noc_counters
    from tt_llk_perf import riscv_pmc as _riscv_pmc
    from tt_llk_perf import router_counters as _router_counters
    from tt_llk_perf.headers import counter_type_names, num_neos

OpDict = Dict[str, Any]
DeviceOpsDict = Dict[int, List[OpDict]]


class _TracyCounterView:
    """CounterView over the Tracy rows of one (op, core); cycles() answers per counter, else per bank."""

    _BANK_REF = {
        "FPU": ("FPU_COUNTER", "SFPU_COUNTER", "MATH_COUNTER"),
        "INSTRN_THREAD": ("THREAD_STALLS_0", "THREAD_STALLS_1", "THREAD_STALLS_2", "THREAD_INSTRUCTIONS_0"),
        "TDMA_PACK": ("PACKER_BUSY", "PACKER0_DEST_READ_REQ", "MATH_NOT_SCOREBOARD_STALLED"),
        "TDMA_UNPACK": ("MATH_INSTRN_AVAILABLE", "SRCA_WRITE_REQ", "UNPACK0_BUSY_THREAD0"),
    }

    @staticmethod
    def _bank_of(name: str) -> str:
        """Bank of a counter name, for captures that hold none of the _BANK_REF anchors."""
        if name.startswith(_mc.L1_CLIENT_PREFIX):
            return "L1_CLIENT"
        if name.startswith("L1_"):
            return "L1"
        if name in ("FPU_COUNTER", "SFPU_COUNTER", "MATH_COUNTER"):
            return "FPU"
        if (
            "_INSTRN_AVAILABLE_" in name
            or name.startswith(("THREAD_STALLS_", "THREAD_INSTRUCTIONS_", "WAITING_FOR_"))
            or name == "ANY_THREAD_STALL"
            or name in _mc.STALL_REASON_COUNTERS.values()
        ):
            return "INSTRN_THREAD"
        if name.startswith(("PACKER_", "DEST_READ_GRANTED_")) or name in (
            "MATH_NOT_STALLED_DEST_WR_PORT",
            "MATH_NOT_SCOREBOARD_STALLED",
        ):
            return "TDMA_PACK"
        return "TDMA_UNPACK"

    def __init__(self, values: dict, refs: dict, is_blackhole: bool = False):
        self._v = values
        self._r = refs
        self._is_blackhole = is_blackhole

    def count(self, bank: str, counter_name: str) -> float:
        return float(self._v.get(counter_name, 0.0))

    def cycles(self, bank: str, counter_name: "str | None" = None) -> float:
        # Multipass replays the workload per group, so each row carries the reference count of its own pass.
        if counter_name is not None and counter_name in self._r:
            return float(self._r[counter_name])
        for cand in self._BANK_REF.get(bank, ()):
            if cand in self._r:
                return float(self._r[cand])
        # Every counter of a bank shares its ref cnt (L1_CLIENT: the wall-clock capture window), so any member will do.
        for name, rc in self._r.items():
            if self._bank_of(str(name)) == bank:
                return float(rc)
        return 0.0

    def has(self, counter_name: str) -> bool:
        return counter_name in self._v

    def is_blackhole(self) -> bool:
        return self._is_blackhole


def _is_blackhole(device_arch) -> bool:
    return "blackhole" in str(device_arch).lower()


def _is_quasar(device_arch) -> bool:
    return "quasar" in str(device_arch).lower()


# Quasar l1_client selection -> counter name, re-exported from the engine for the decode path and its tests.
quasar_l1_client_label = _mc.quasar_l1_client_label


def compute_metrics_per_op(perf_counter_df, device_arch=""):
    """Per-op metrics per reader (BRISC per core on tt-1xx, NEO on Quasar), then min/median/max/avg per key."""
    import math

    result = {}
    for op, op_df in perf_counter_df.groupby(["run_host_id", "trace_id_count"]):
        per_core = []
        for _, core_df in op_df.groupby(["core_x", "core_y", "risc_type"]):
            values = dict(zip(core_df["counter type"], core_df["value"]))
            refs = dict(zip(core_df["counter type"], core_df["ref cnt"]))
            view = _TracyCounterView(values, refs, _is_blackhole(device_arch))
            metrics = _mc.compute_metrics(view)
            metrics.update(_mc.compute_l1_client_metrics(view, values.keys()))
            per_core.append(metrics)
        agg = {}
        keys = []
        for d in per_core:
            keys += [k for k in d if k not in keys]
        for key in keys:
            vals = [
                d[key]
                for d in per_core
                if d.get(key) is not None and not (isinstance(d[key], float) and math.isnan(d[key]))
            ]
            if vals:
                s = sorted(vals)
                n = len(s)
                median = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
                agg[key] = {"min": min(vals), "median": median, "max": max(vals), "avg": sum(vals) / n}
            else:
                agg[key] = {"min": None, "median": None, "max": None, "avg": None}
        result[op] = agg
    return result


# Parsed from the PerfCounterType enum in tt-llk so the names cannot drift from the compiled ordinals.
COUNTER_TYPE_NAMES = counter_type_names()
# Quasar reports one record per NEO, so a full grid holds this many readers per compute core.
NEOS_PER_CORE = num_neos()


# Legacy column names kept for existing consumers; every other column derives from METRIC_LABELS.
_LEGACY_AVG_GRID_COLUMNS = {
    "SFPU Util": "Avg SFPU util on full grid (%)",
    "FPU Util": "Avg FPU util on full grid (%)",
    "MATH Util": "Avg Math util on full grid (%)",
}
# Re-exported for other consumers (process_ops_logs) so the classification stays single-sourced.
RATIO_LABELS = _mc.RATIO_LABELS
is_ratio_label = _mc.is_ratio_label


def _metric_suffix(label):
    return " (ratio)" if _mc.is_ratio_label(label) else " (%)"


def _build_perf_counter_csv_headers():
    headers = []
    for label in _mc.METRIC_LABELS.values():
        suffix = _metric_suffix(label)
        headers.append(f"{label} Min{suffix}")
        headers.append(f"{label} Median{suffix}")
        headers.append(f"{label} Max{suffix}")
        headers.append(f"{label} Avg{suffix}")
    # Grid-wide averages over the kernel duration (idle cores included); only a host+device run can fill them.
    headers.extend(_LEGACY_AVG_GRID_COLUMNS.values())
    return headers


PERF_COUNTER_CSV_HEADERS = _build_perf_counter_csv_headers()


def extract_perf_counters(events: List[Any]) -> Optional[pd.DataFrame]:
    # If perf counter data exists, extract relevant columns and return as a dataframe
    EVENT_METADATA_IDX = 0
    EVENT_TIMESTAMP_IDX = 1
    EVENT_RISC_TYPE_IDX = 3
    EVENT_CORE_COORDS_IDX = 4
    PERF_COUNTER_ID = 9090

    try:
        # Process events: extract metadata, add timestamp and coords
        perf_counter_events = []
        for event in events:
            metadata = event[EVENT_METADATA_IDX]
            if metadata["id"] == PERF_COUNTER_ID:
                raw_md = metadata.get("meta_data", "")
                if not raw_md:
                    continue
                try:
                    meta_dict = json.loads(raw_md.replace(";", ",").replace("'", '"'))
                except (json.JSONDecodeError, AttributeError):
                    continue

                # Decode counter type to human-readable name
                counter_type_raw = meta_dict.get("counter type", 0)
                # Handle both integer ID and string name formats
                if isinstance(counter_type_raw, str):
                    counter_type_name = counter_type_raw
                else:
                    counter_type_name = COUNTER_TYPE_NAMES.get(counter_type_raw, f"UNKNOWN_{counter_type_raw}")
                # Quasar l1_client records carry the run selection, which names the counter instead of the enum.
                counter_sel = meta_dict.get("counter sel")
                if counter_type_name == "QUASAR_L1_CLIENT_EVENT" and counter_sel is not None:
                    counter_type_name = quasar_l1_client_label(counter_sel)

                risc_type = event[EVENT_RISC_TYPE_IDX]
                neo = meta_dict.get("neo")
                if neo is not None and str(risc_type).startswith("QUASAR_"):
                    # DM0 reads all four NEOs on Quasar; keep each NEO its own reader.
                    risc_type = f"QUASAR_NEO{neo}"
                perf_counter_events.append(
                    {
                        "run_host_id": metadata["run_host_id"],
                        "trace_id_count": metadata["trace_id_count"],
                        "record time": event[EVENT_TIMESTAMP_IDX],
                        "core_x": event[EVENT_CORE_COORDS_IDX][0],
                        "core_y": event[EVENT_CORE_COORDS_IDX][1],
                        "risc_type": risc_type,
                        "counter type": counter_type_name,  # Use human-readable name
                        "value": meta_dict.get("value", 0),
                        "ref cnt": meta_dict.get("ref cnt", 0),
                    }
                )

        if perf_counter_events:
            return pd.DataFrame(perf_counter_events)
    except (KeyError, TypeError, AttributeError) as e:
        logger.exception("Failed to extract perf counter events: %s", e)
    return None


# The counters are 32-bit deltas; the wall clock ticks about once per core cycle, so a window this long has wrapped.
RISCV_PMC_WRAP_TICKS = 1 << 32


def decode_riscv_pmc_markers(rows: List[Dict[str, Any]], device_arch: str) -> Optional[pd.DataFrame]:
    """One row per core launch from the RISC-V monitor markers of a device log; tt_llk_perf/riscv_pmc.py has the
    marker layout.

    Each row is a dict with device_id (the PCIe slot column), run_host_id, core_x, core_y, risc_type, marker_id,
    record_time and data. A mesh op gives every chip one run_host_id, so launches are keyed by device too. The streams
    of a core are paired in time order, so a stream cut short by a full profiler buffer yields fewer rows.

    Rows that also carry zone_name and type (the zone columns of the device log) give each launch its enclosing zone:
    the latest *-KERNEL (or *-FW) zone start of the same core before the markers. A launch whose zone is
    RISCV_PMC_WRAP_TICKS or longer has wrapped its 32-bit deltas, so its counts and metrics read None and wrapped is
    True; wrapped is None when no zone is available. The window column says what the deltas cover: kernel, or launch
    on Quasar DM0, which runs no kernel.
    """
    all_ids = _riscv_pmc.MARKER_IDS + _riscv_pmc.UPPER_MARKER_IDS
    streams: Dict[Tuple, Dict[int, List[Tuple[int, int]]]] = {}
    zone_starts: Dict[Tuple, List[Tuple[int, bool]]] = {}
    for row in rows:
        key = (row["device_id"], row["run_host_id"], row["core_x"], row["core_y"], row["risc_type"])
        zone = str(row.get("zone_name") or "")
        if row.get("type") == "ZONE_START" and zone.endswith(("-KERNEL", "-FW")):
            zone_starts.setdefault(key, []).append((int(row["record_time"]), zone.endswith("-KERNEL")))
            continue
        marker_id = row.get("marker_id")
        if marker_id is None or int(marker_id) not in all_ids:
            continue
        marker_id = int(marker_id)
        streams.setdefault(key, {i: [] for i in all_ids})[marker_id].append((int(row["record_time"]), int(row["data"])))
    out = []
    for (device_id, run_host_id, core_x, core_y, risc_type), by_id in streams.items():
        starts = sorted(zone_starts.get((device_id, run_host_id, core_x, core_y, risc_type), []))
        kind = _riscv_pmc.core_kind(device_arch, risc_type)
        if kind is None:
            continue
        counts, cycles, events = (sorted(by_id[i]) for i in _riscv_pmc.MARKER_IDS)
        counts_upper, events_upper = (sorted(by_id[i]) for i in _riscv_pmc.UPPER_MARKER_IDS)
        for n, ((time, c), (_, y), (_, e)) in enumerate(zip(counts, cycles, events)):
            cu = counts_upper[n][1] if n < len(counts_upper) else 0
            eu = events_upper[n][1] if n < len(events_upper) else 0
            launch = _riscv_pmc.unpack_launch(c, y, e, cu, eu)
            decoded = _riscv_pmc.decode_launch(device_arch, kind, launch)
            before = [s for s in starts if s[0] <= time]
            # A kernel zone start is the tighter bound, so it wins over the firmware zone that encloses it.
            zone_start = max((s for s in before if s[1]), default=None, key=lambda s: s[0]) or max(
                before, default=None, key=lambda s: s[0]
            )
            wrapped = None if zone_start is None else time - zone_start[0] >= RISCV_PMC_WRAP_TICKS
            metrics = {k: (None if wrapped else v) for k, v in decoded["metrics"].items()}
            out.append(
                {
                    "device_id": device_id,
                    "run_host_id": run_host_id,
                    "core_x": core_x,
                    "core_y": core_y,
                    "risc_type": risc_type,
                    "record time": time,
                    "window": "launch" if risc_type == "QUASAR_DM0" else "kernel",
                    "wrapped": wrapped,
                    "event3": decoded["event3"],
                    "event4": decoded["event4"],
                    **{k: decoded[k] for k in ("event5", "event6") if k in decoded},
                    **{
                        f"count{i}": None if wrapped else getattr(launch, f"pmc{i}")
                        for i in ((3, 4, 5, 6) if "event5" in decoded else (3, 4))
                    },
                    "mcycle": None if wrapped else decoded["mcycle"],
                    "minstret": None if wrapped else decoded["minstret"],
                    **metrics,
                }
            )
    return pd.DataFrame(out) if out else None


RISCV_PMC_REPORT_NAME = "riscv_pmc_report.csv"
RISCV_PMC_REPORT_IDS = ("device_id", "run_host_id", "core_x", "core_y", "risc_type", "window", "wrapped")
RISCV_PMC_REPORT_RAW = ("mcycle", "minstret", "event3", "event4", "event5", "event6")


def _read_marker_log(device_log_path: Path, marker_ids, with_zones: bool = False):
    """The architecture and the TS_DATA marker rows with the given timer ids of a device log, the kernel and firmware zone
    starts too with with_zones. None when the log is missing or has no such marker."""
    device_log_path = Path(device_log_path)
    if not device_log_path.is_file():
        return None
    with device_log_path.open() as f:
        arch = f.readline().split(",")[0].replace("ARCH:", "").strip()
    log = pd.read_csv(device_log_path, skiprows=1, skipinitialspace=True, na_filter=False)
    is_marker = (log["type"] == "TS_DATA") & log["timer_id"].isin(marker_ids)
    if not is_marker.any():
        return None
    keep = is_marker
    if with_zones:
        keep = keep | ((log["type"] == "ZONE_START") & log["zone name"].str.endswith(("-KERNEL", "-FW")))
    rows = [
        {
            "device_id": r["PCIe slot"],
            "run_host_id": r["run host ID"],
            "core_x": r["core_x"],
            "core_y": r["core_y"],
            "risc_type": r["RISC processor type"],
            "marker_id": r["timer_id"],
            "record_time": r["time[cycles since reset]"],
            "data": r["data"],
            "zone_name": r["zone name"],
            "type": r["type"],
        }
        for _, r in log[keep].iterrows()
    ]
    return arch, rows


def write_riscv_pmc_report(device_log_path: Path, out_folder: Path) -> Optional[Path]:
    """Write RISCV_PMC_REPORT_NAME next to the ops report: one row per launch and core, from the device log's RISC-V
    monitor markers. Returns None and writes nothing when the log has none."""
    marker_log = _read_marker_log(device_log_path, _riscv_pmc.MARKER_IDS + _riscv_pmc.UPPER_MARKER_IDS, with_zones=True)
    if marker_log is None:
        return None
    arch, rows = marker_log
    df = decode_riscv_pmc_markers(rows, arch)
    if df is None:
        return None
    # Ratio metrics get " (ratio)" and rates " (%)", like the Tensix counter columns of the ops report.
    metrics = {
        k: _riscv_metrics.riscv_metric_label(k) + (" (ratio)" if _riscv_metrics.riscv_is_ratio_key(k) else " (%)")
        for k in df.columns
        if k.startswith(_riscv_metrics.RISCV_PREFIX)
    }
    counts = [c for c in df.columns if c.startswith("count")]
    columns = [c for c in RISCV_PMC_REPORT_IDS + RISCV_PMC_REPORT_RAW if c in df.columns] + counts + list(metrics)
    names = {"device_id": "device", "run_host_id": "run host id", "core_x": "core x", "core_y": "core y"}
    df = df[columns].rename(columns={**names, "risc_type": "RISC", **metrics})
    out_path = Path(out_folder) / RISCV_PMC_REPORT_NAME
    df.to_csv(out_path, index=False)
    logger.info(f"RISC-V PMC report generated at: {out_path}")
    return out_path


def decode_noc_counter_markers(rows: List[Dict[str, Any]], device_arch: str) -> Optional[pd.DataFrame]:
    """One row per tile launch and NoC from the NoC interface counter markers of a device log; tt_llk_perf/noc_counters.py
    has the marker layout.

    Each row is a dict with device_id (the PCIe slot column), run_host_id, core_x, core_y, risc_type, marker_id,
    record_time and data. A launch with a pair missing (a full profiler buffer) is skipped.
    """
    out = []
    for (device_id, run_host_id, core_x, core_y, risc_type, time), by_id in _noc_counters.group_launches(rows).items():
        if not _noc_counters.capture_core(device_arch, risc_type) or _noc_counters.HEADER_MARKER_ID not in by_id:
            continue
        pairs = {
            marker_id - _noc_counters.PAIR_MARKER_ID_BASE: data
            for marker_id, data in by_id.items()
            if marker_id != _noc_counters.HEADER_MARKER_ID
        }
        try:
            decoded = _noc_counters.decode_noc_launch(
                device_arch, _noc_counters.unpack_launch(by_id[_noc_counters.HEADER_MARKER_ID], pairs)
            )
        except ValueError as e:
            logger.warning("Skipping NoC counter launch at {} core {},{}: {}", time, core_x, core_y, e)
            continue
        for noc, counts in decoded["counts"].items():
            out.append(
                {
                    "device_id": device_id,
                    "run_host_id": run_host_id,
                    "core_x": core_x,
                    "core_y": core_y,
                    "risc_type": risc_type,
                    "record time": time,
                    "noc": noc,
                    "word_bytes": decoded["word_bytes"],
                    **counts,
                    **decoded["metrics"][noc],
                }
            )
    return pd.DataFrame(out) if out else None


NOC_COUNTERS_REPORT_NAME = "noc_counters_report.csv"


def write_noc_counters_report(device_log_path: Path, out_folder: Path) -> Optional[Path]:
    """Write NOC_COUNTERS_REPORT_NAME next to the ops report: one row per launch, core and NoC, from the device log's NoC
    counter markers. Returns None and writes nothing when the log has none."""
    marker_log = _read_marker_log(device_log_path, _noc_counters.MARKER_IDS)
    if marker_log is None:
        return None
    arch, rows = marker_log
    df = decode_noc_counter_markers(rows, arch)
    if df is None:
        return None
    names = {"device_id": "device", "run_host_id": "run host id", "core_x": "core x", "core_y": "core y"}
    out_path = Path(out_folder) / NOC_COUNTERS_REPORT_NAME
    df.rename(columns={**names, "risc_type": "RISC"}).to_csv(out_path, index=False)
    logger.info(f"NoC counters report generated at: {out_path}")
    return out_path


def decode_router_counter_markers(rows: List[Dict[str, Any]], device_arch: str) -> Optional[pd.DataFrame]:
    """One row per tile launch and NoC from the router counter markers (ids 9120 to 9136) of a device log.

    Each row is a dict with run_host_id, core_x, core_y, risc_type, marker_id, record_time and data. The markers of a
    launch share one timestamp. A launch with a pair missing (a full profiler buffer) is skipped. The result has one
    column per captured port, or per port and virtual channel, the output and input totals and what one count is.
    """
    out = []
    for (run_host_id, core_x, core_y, risc_type, time), by_id in _router_counters.group_launches(rows).items():
        if not _router_counters.capture_core(device_arch, risc_type) or _router_counters.HEADER_MARKER_ID not in by_id:
            continue
        pairs = {
            marker_id - _router_counters.PAIR_MARKER_ID_BASE: data
            for marker_id, data in by_id.items()
            if marker_id != _router_counters.HEADER_MARKER_ID
        }
        try:
            decoded = _router_counters.decode_router_launch(
                device_arch, _router_counters.unpack_launch(by_id[_router_counters.HEADER_MARKER_ID], pairs)
            )
        except ValueError as e:
            logger.warning("Skipping router counter launch at {} core {},{}: {}", time, core_x, core_y, e)
            continue
        for noc, counts in decoded["counts"].items():
            out.append(
                {
                    "run_host_id": run_host_id,
                    "core_x": core_x,
                    "core_y": core_y,
                    "risc_type": risc_type,
                    "record time": time,
                    "noc": noc,
                    "count_kind": decoded["count_kind"],
                    **counts,
                    **decoded["metrics"][noc],
                }
            )
    return pd.DataFrame(out) if out else None


def print_counter_statistics_summary(perf_counter_df: pd.DataFrame, device_id: int) -> None:
    """Print statistics for all raw performance counters."""
    if perf_counter_df is None or perf_counter_df.empty:
        return

    print("\n" + "=" * 100)
    print(f"PERFORMANCE COUNTER STATISTICS - DEVICE {device_id}")
    print("=" * 100)

    # Group by operation
    grouped = perf_counter_df.groupby(["run_host_id", "trace_id_count"])
    total_ops = len(grouped)

    print(f"\nTotal operations with counter data: {total_ops}")

    # Get all unique counter types
    counter_types = sorted(perf_counter_df["counter type"].unique())

    print("\n" + "=" * 100)
    print("RAW COUNTER VALUES")
    print("=" * 100)
    print(f"{'Counter Type':<40} {'Statistic':<12} {'Ops':>8} {'Min':>15} {'Median':>15} {'Max':>15} {'Avg':>15}")
    print("-" * 100)

    for counter_type in counter_types:
        counter_data = perf_counter_df[perf_counter_df["counter type"] == counter_type]
        counter_grouped = counter_data.groupby(["run_host_id", "trace_id_count"])

        # Calculate statistics across operations
        min_vals = counter_grouped["value"].min()
        median_vals = counter_grouped["value"].median()
        max_vals = counter_grouped["value"].max()
        avg_vals = counter_grouped["value"].mean()

        ops_with_data = len(counter_grouped)

        # Print value statistics
        print(
            f"{counter_type:<40} {'Value':<12} {ops_with_data:>8} "
            f"{min_vals.min():>15.1f} {median_vals.median():>15.1f} "
            f"{max_vals.max():>15.1f} {avg_vals.mean():>15.1f}"
        )

    print("\n" + "=" * 100 + "\n")


def print_efficiency_metrics_summary(metrics_df: pd.DataFrame, device_id: int) -> None:
    """Print a summary of calculated efficiency metrics grouped by metric type."""
    if metrics_df is None or metrics_df.empty:
        return

    print("\n" + "=" * 100)
    print(f"EFFICIENCY METRICS SUMMARY - DEVICE {device_id}")
    print("=" * 100)

    print(f"\nTotal operations with metrics: {len(metrics_df)}")

    ratio_metrics = [label for label in _mc.METRIC_LABELS.values() if label in RATIO_LABELS]
    pct_metrics = [label for label in _mc.METRIC_LABELS.values() if label not in RATIO_LABELS]
    # Quasar l1_client metrics are named after the run selection, so they come from the frame.
    for _suffix, _family in ((" Avg (%)", pct_metrics), (" Avg (ratio)", ratio_metrics)):
        _family.extend(
            sorted(
                col[: -len(_suffix)]
                for col in metrics_df.columns
                if str(col).startswith(_mc.L1_CLIENT_PREFIX) and str(col).endswith(_suffix)
            )
        )

    # For each base metric, display a table with Min/Median/Max/Avg rows
    for base_metric in pct_metrics + ratio_metrics:
        is_ratio = _mc.is_ratio_label(base_metric)
        suffix = " (ratio)" if is_ratio else " (%)"
        unit = "" if is_ratio else "%"

        # Skip metrics that have no data columns (e.g. BH-dead counters)
        avg_col = f"{base_metric} Avg{suffix}"
        if avg_col not in metrics_df.columns or metrics_df[avg_col].dropna().empty:
            continue

        print("\n" + "=" * 80)
        print(f"{base_metric.upper()}")
        print("=" * 80)

        # Create table header
        print(f"{'Statistic':<12} {'Ops with Data':>15} {'Range':>30} {'Mean':>12}")
        print("-" * 80)

        # Check each statistic
        total_ops = len(metrics_df)
        for stat in ["Min", "Median", "Max", "Avg"]:
            col_name = f"{base_metric} {stat}{suffix}"
            if col_name in metrics_df.columns:
                non_nan = metrics_df[col_name].dropna()
                if len(non_nan) > 0:
                    ops_with_data = f"{len(non_nan)}/{total_ops}"
                    range_str = f"{non_nan.min():.2f}{unit} - {non_nan.max():.2f}{unit}"
                    mean_str = f"{non_nan.mean():.2f}{unit}"
                else:
                    ops_with_data = f"0/{total_ops}"
                    range_str = "N/A"
                    mean_str = "N/A"

                print(f"{stat:<12} {ops_with_data:>15} {range_str:>30} {mean_str:>12}")

    print("\n" + "=" * 100 + "\n")


def compute_perf_counter_metrics(perf_counter_df, device_arch, total_compute_cores):
    """{per_op_stats, per_op_counts}: engine metrics keyed by METRIC_LABELS, plus raw average counts."""
    per_op = compute_metrics_per_op(perf_counter_df, device_arch)
    per_op_stats = {}
    for op, metrics in per_op.items():
        for key, stats in metrics.items():
            label = _mc.metric_label(key)
            # A metric with no value anywhere gets no column: the L1 two-pass merge in process_model_log finds the
            # pass 2 metrics by their absence from the pass 1 ops CSV.
            for stat in ("min", "median", "max", "avg"):
                if stats[stat] is not None:
                    per_op_stats.setdefault(label, {"min": {}, "median": {}, "max": {}, "avg": {}})[stat][op] = stats[
                        stat
                    ]

    per_op_counts = {}
    for out_key, cname in (
        ("avg_sfpu_count", "SFPU_COUNTER"),
        ("avg_fpu_count", "FPU_COUNTER"),
        ("avg_math_count", "MATH_COUNTER"),
    ):
        mask = perf_counter_df["counter type"] == cname
        if mask.any():
            grouped = perf_counter_df[mask].groupby(["run_host_id", "trace_id_count"])["value"]
            # Util over the full grid: divide by every reader the grid has, not by the ones that reported;
            # an idle NEO contributes a zero.
            divisor = total_compute_cores * (NEOS_PER_CORE if _is_quasar(device_arch) else 1)
            per_op_counts[out_key] = (grouped.sum() / divisor).to_dict()

    return {"per_op_stats": per_op_stats, "per_op_counts": per_op_counts}


def compute_device_only_metrics(
    perf_counter_df: pd.DataFrame,
    device_arch: str = "",
) -> Tuple[Dict[str, Dict], List[Dict]]:
    """(agg_metrics, eff_summary_rows) from the shared engine; the summary rows keep the historical CSV order."""
    per_op = compute_metrics_per_op(perf_counter_df, device_arch)
    agg_metrics: Dict[str, Dict] = {}
    for op, metrics in per_op.items():
        for key, stats in metrics.items():
            label = _mc.metric_label(key)
            for stat in ("min", "median", "max", "avg"):
                if stats[stat] is not None:
                    agg_metrics.setdefault(label, {"min": {}, "median": {}, "max": {}, "avg": {}})[stat][op] = stats[
                        stat
                    ]

    # Quasar l1_client metrics are named after the run selection, so they are appended from the data.
    _ratio_metric_names = [label for label in _mc.METRIC_LABELS.values() if label in RATIO_LABELS]
    _pct_metric_names = [label for label in _mc.METRIC_LABELS.values() if label not in RATIO_LABELS]
    for label in sorted(label for label in agg_metrics if str(label).startswith(_mc.L1_CLIENT_PREFIX)):
        (_ratio_metric_names if _mc.is_ratio_label(label) else _pct_metric_names).append(label)

    eff_summary_rows: List[Dict] = []
    first_stat = next(iter(agg_metrics.values()), {}).get("min", {})
    for key in first_stat.keys():
        row: Dict[str, object] = {}
        for base_name in _pct_metric_names:
            if base_name in agg_metrics:
                mm = agg_metrics[base_name]
                for stat in ["min", "median", "max", "avg"]:
                    stat_cap = stat.capitalize() if stat != "avg" else "Avg"
                    row[f"{base_name} {stat_cap} (%)"] = mm[stat].get(key, nan)
        for base_name in _ratio_metric_names:
            if base_name in agg_metrics:
                mm = agg_metrics[base_name]
                for stat in ["min", "median", "max", "avg"]:
                    stat_cap = stat.capitalize() if stat != "avg" else "Avg"
                    row[f"{base_name} {stat_cap} (ratio)"] = mm[stat].get(key, nan)
        eff_summary_rows.append(row)

    return agg_metrics, eff_summary_rows


def get_device_op_data(ops: Dict[int, OpDict], host_device_op_compare) -> Tuple[DeviceOpsDict, bool]:
    """Group host ops per device and record whether trace runs exist."""

    logger.info(f"Getting device ops")
    deviceOps = {}
    hasTraceRuns = False
    for opID, opData in ops.items():
        if "device_id" in opData:
            deviceID = opData["device_id"]
            if deviceID not in deviceOps:
                deviceOps[deviceID] = [opData]
            else:
                deviceOps[deviceID].append(opData)
        if "metal_trace_id" in opData and opData["metal_trace_id"] is not None:
            hasTraceRuns = True

    for deviceID in deviceOps:
        deviceOps[deviceID].sort(key=host_device_op_compare)

    return deviceOps, hasTraceRuns
