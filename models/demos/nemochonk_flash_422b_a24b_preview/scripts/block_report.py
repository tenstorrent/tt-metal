# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Combine the two stage logs into one batch-one block report and throughput estimate."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

import numpy as np

from ..reference.config import load_config, moe_layers
from ..tests.perf.block_limits import MOE_US, TRACE_US, block_cases, budget_samples, moe_fixture_starts
from ..tt.model_config import FlashConfig
from ..tt.stage import CHUNK
from .kv_traffic import ROW_BYTES, VK_ROW_BYTES
from .mesh_traffic import COMBINE_BYTES, DIRECTIONS, DISPATCH_BYTES, relay_traffic
from .operation_cost import summary_storage
from .reference_perf import reference_timings
from .roofline import KDA_SPILL_MIB, MIB, owner_roofline, peak_weight_rate, roofline
from .routed_layout import CHECKPOINT_CONVERSIONS, PAIR_BLOCKS

MAX_NRMSE = 0.10

# Heads per relay worker and the seven-bit KDA preparation mask.
_GDP_LAYOUTS = {"standard": (2, 95), "single": (1, 95), "resident": (1, 127)}


# A historical record predates all optional GDP modes. Record every field
# that can affect the timed programs, including the two independent uses
# of FP32 state inside the scan and across the relay.
_GDP_DEFAULTS = dict(
    gdp_placement="standard",
    parallel_summary_paths=False,
    gdp_direct_prep=False,
    relay_state_width=128,
    share_summary_state=False,
)
_GDP_LABELS = {
    "gdp_placement": "placement",
    "parallel_summary_paths": "summary paths",
    "gdp_direct_prep": "preparation",
    "relay_state_width": "relay state width",
    "share_summary_state": "scan state storage",
}
_GDP_CHANGES = {
    ("gdp_placement", "standard", "single"): ("relay", "standard", "single"),
    ("gdp_placement", "single", "resident"): ("decay", "single", "resident"),
    ("parallel_summary_paths", False, True): ("paths", "serial", "parallel"),
    ("gdp_direct_prep", False, True): ("preparation", "packed", "direct"),
    ("relay_state_width", 128, 64): ("state", "square", "compact"),
    ("share_summary_state", False, True): ("storage", "separate", "shared"),
}


def _gdp_settings(row, previous=None, *, sweep=False):
    settings = {}
    for name, default in _GDP_DEFAULTS.items():
        # Sweep captures have always recorded the number of summary paths.
        value = row.get(name, None if sweep and name == "parallel_summary_paths" else default)
        if (
            type(value) is not type(default)
            or (name == "gdp_placement" and value not in _GDP_LAYOUTS)
            or (name == "relay_state_width" and value not in (64, 128))
            or (previous is not None and previous[name] != value)
        ):
            message = "Wrong GDP scan" if sweep else "Mixed or invalid GDP"
            raise ValueError(f"{message} {_GDP_LABELS[name]} at layer {row['layer']}, start {row['start']}")
        settings[name] = value
    return settings


def logged_cases(paths):
    for path in paths:
        with path.open(errors="replace") as lines:
            for line in lines:
                if "Flash block {" in line:
                    yield json.loads(line.split("Flash block ", 1)[1])


def _parity(row, prefix=""):
    pcc, error = (row[prefix + key] for key in ("pcc", "nrmse"))
    return math.isfinite(pcc) and math.isfinite(error) and 0.99 <= pcc <= 1.0 and 0.0 <= error <= MAX_NRMSE


def _trace_groups(cfg, rows):
    """Sum per-layer order statistics on each assigned stage, never across starts."""
    ranks = {i: rank for rank in range(2) for _, i in block_cases(cfg, rank)}
    groups = {}
    for row in rows:
        key = row["block"], ranks[row["layer"]], row["start"]
        groups.setdefault(key, []).append(row)
    return groups


def _trace_band(rows):
    """The 4th, 8th and 12th of 15 validated host replays give the quartiles.

    These are sums of isolated measurements. There is no synchronized
    replay across different layers and no independence assumption.
    """
    times = [sorted(row["replay_ms"]) for row in rows]
    return {name: math.fsum(t[index] for t in times) for name, index in (("q1_ms", 3), ("median_ms", 7), ("q3_ms", 11))}


def _compare_traces(cfg, pairs, *, dispatch_only=False, serving=False):
    """Diagnostic for matched full-block timings. Preserve the original accuracy and timing gates."""
    baseline, trial = zip(*pairs, strict=True)
    old = _trace_groups(cfg, baseline)
    new = _trace_groups(cfg, trial)
    comparisons = []
    for key, rows in sorted(new.items()):
        block, rank, start = key
        before, after = _trace_band(old[key]), _trace_band(rows)
        # Shortening a packet has no effect when this prefix gathers KV.
        # Never credit an apparent speedup of that negative control.
        affected = not dispatch_only or rows[0]["kv_transfer"] == "dispatch"
        low = before["q1_ms"] - after["q3_ms"]
        high = before["q3_ms"] - after["q1_ms"]
        signal = "faster" if low > 0 else "slower" if high < 0 else "overlap"
        passes = sum(all(value <= limit for _, value, limit in budget_samples(row)) for row in rows)
        comparisons.append(
            dict(
                block=block,
                rank=rank,
                start=start,
                calls=len(rows),
                affected=affected,
                control=before,
                candidate=after,
                saved_ms=before["median_ms"] - after["median_ms"],
                signal=signal,
                timing_passes=passes,
            )
        )
    measured = [x for x in comparisons if x["affected"]]
    controls = [x for x in comparisons if not x["affected"]]
    raw = [r for r in trial if r["block"] == "moe" or r["start"] == 0]
    stored = [] if serving else [r for r in trial if r["block"] == "moe"]
    return dict(
        by_stage=comparisons,
        affected_groups=len(measured),
        faster_groups=sum(x["signal"] == "faster" for x in measured),
        slower_groups=sum(x["signal"] == "slower" for x in measured),
        overlapping_groups=sum(x["signal"] == "overlap" for x in measured),
        control_shifts=sum(x["signal"] != "overlap" for x in controls),
        timing_passes=sum(x["timing_passes"] for x in comparisons),
        timing_cases=len(trial),
        original_passes=sum(_parity(row) for row in raw),
        original_cases=len(raw),
        stored_passes=sum(_parity(row, "packed_") for row in stored),
        stored_cases=len(stored),
    )


def _dispatch_profile(row):
    """Check the counters against the directed link table from this invocation."""
    t = row["dispatch_traffic"]
    links = np.asarray(t["rows_by_link"])
    if (
        links.shape != (16, 4, 2)
        or links.dtype.kind not in "iu"
        or (links > CHUNK).any()
        or (links < 0).any()
        or links[:4, 3].any()
        or links[12:, 2].any()
    ):
        raise ValueError("Invalid 4x4 dispatch link counters")
    pos = int(links.argmax())
    chip, direction, lane = np.unravel_index(pos, links.shape)
    peak = int(links.max())
    expected = (int(chip), DIRECTIONS[direction], int(lane)) if peak else (None, None, None)
    size = peak * DISPATCH_BYTES
    remote = t["remote_results"]
    if (
        t["route_words_checked"] is not True
        or t["hops"] != int(links.sum())
        or t["peak_rows"] != peak
        or (t["source_chip"], t["direction"], t["lane"]) != expected
        or t["peak_link_bytes"] != size
        or not math.isclose(t["link_us"], size / 25_000)
        or not 0 <= t["destination_rows"] <= t["hops"] <= 15 * CHUNK
        or not t["destination_rows"] <= remote <= 10 * CHUNK
        or t["combine_bytes"] != remote * COMBINE_BYTES
        or not t["combine_bytes"] / 16 <= t["peak_return_bytes"] <= min(row["max_load"], remote) * COMBINE_BYTES
        or t["peak_return_bytes"] % COMBINE_BYTES
    ):
        raise ValueError("Inconsistent dispatch or return payload")
    return dict(t, dispatch_us=row["op_us"]["sparse_dispatch_2d"])


def _balanced_routed_ms(layers):
    """Lower bound even if the experts could be reassigned for each prompt.

    A new owner still has to read a whole expert and compute whole 32-row tiles.
    With a uniform layout their costs are constant. At least one of the 16 chips
    must read the rounded-up average number of active experts. Independently,
    one must do at least the rounded-up average number of tiles. Allow those two
    maxima to occur on different chips and the two projections to overlap.
    """
    total = 0.0
    for layer in layers:
        costs = layer.get("split_floor_us")
        if not costs or layer.get("up_residual", {}).get("per_chip", 32) != 32:
            return None
        reads = costs["dram"] * math.ceil(layer["active"] / 16) / layer["peak"]
        compute = max(costs["w1"], costs["w2"]) * math.ceil(layer["tiles"] / 16) / layer["peak_tiles"]
        total += max(reads, compute)
    return total / 1000


def _active_dram(stages, work, dram_gbs):
    """Pool the sixteen DRAM interfaces across all layers, even if the busy chip changes.

    Charge one read for each active expert at the uniform weight size in its layer.
    The aggregate model's other reads and writes share this bandwidth even when all
    arithmetic and communication overlap. This estimate has no per-layer barriers.
    """
    rate = 16 * dram_gbs * 1e6
    non_routed = sum(bytes_ for key, (_, bytes_) in work.items() if key != "routed")
    summary = []
    for stage in stages:
        # The per-layer weight floor charges the peak owner. Here each active
        # expert contributes just once, irrespective of owner or number of tiles.
        rows = stage["layers"]
        routed = sum(round(row["weight_ms"] * dram_gbs * 1e6 * row["active"] / row["peak"]) for row in rows)
        total = routed + non_routed
        summary.append(
            dict(
                rank=stage["rank"],
                active_expert_reads=sum(r["active"] for r in rows),
                routed_bytes=routed,
                non_routed_bytes=non_routed,
                routed_ms=routed / rate,
                stage_ms=total / rate,
                routed_fraction=routed / total,
            )
        )
    return dict(stages=summary, sustained_ceiling=CHUNK * 1000 / max(r["stage_ms"] for r in summary))


def owner_schedule(owners, *, extra_w1_fraction=0, extra_w2_blocks=0, kda_spill_mib=KDA_SPILL_MIB):
    """Add an explicit serial-phase estimate when all 36 dispatch tables are present.

    Keep the original projection and owner bound intact. Use each dispatch's
    busiest directed link once. Combine overlaps the expert kernel. For each
    mixer add only the work omitted from the projections. Assume the fastest
    arithmetic rate and full chip utilization even for the scan. Estimates
    describe synchronized phases, not a bound on a differently overlapped graph.
    """
    chip_tflops, dram_gbs = 148.5, 512
    bounds = owner_roofline(
        owners,
        chip_tflops=chip_tflops,
        dram_gbs=dram_gbs,
        extra_w1_fraction=extra_w1_fraction,
        extra_w2_blocks=extra_w2_blocks,
    )
    if not any("dispatch_traffic" in r for r in owners.values()):
        return bounds
    if not all("dispatch_traffic" in r for r in owners.values()):
        raise ValueError("Missing isolated dispatch profiles")
    starts = {r["start"] for r in owners.values()}
    if len(starts) != 1 or any(r["layer"] != i or r.get("tokens", CHUNK) != CHUNK for i, r in owners.items()):
        raise ValueError("Expected one complete F1 routing table at the same prior KV length")
    start = starts.pop()
    moe_fixture_starts(start)
    if not math.isfinite(kda_spill_mib) or kda_spill_mib < 0:
        raise ValueError("Invalid GDP DRAM spill")
    work = roofline(
        start + CHUNK,
        "F1",
        chip_tflops=chip_tflops,
        dram_gbs=dram_gbs,
        cut_gbs=50,
        seam_gbs=100,
        kda_spill_mib=kda_spill_mib,
    )["flops_and_bytes"]
    rate = 16 * 4 * chip_tflops * 1e9
    scan_ms = work["delta_product"][0] / rate
    spill_ms = work["kda_intermediates"][1] / (16 * dram_gbs * 1e6)
    stages = []
    for stage in bounds["stages"]:
        for layer in stage["layers"]:
            layer["dispatch_traffic"] = _dispatch_profile(owners[layer["layer"]])
        parts = dict(
            projections_and_experts=stage["stage_ms"],
            dispatch=sum(layer["dispatch_traffic"]["link_us"] for layer in stage["layers"]) / 1000,
            gdp_scan=max(scan_ms, spill_ms),
            index=work["index"][0] / rate,
            sparse=work["sparse"][0] / rate,
        )
        entry = dict(rank=stage["rank"], parts_ms=parts, stage_ms=sum(parts.values()))
        if (balanced := _balanced_routed_ms(stage["layers"])) is not None:
            # Link traffic depends on the reassignment. Even free dispatch and
            # independently optimal placement need at least this much time.
            fixed = entry["stage_ms"] - parts["dispatch"] - stage["serial_ms"]["routed"]
            entry.update(balanced_routed_ms=balanced, balanced_ms_no_dispatch=fixed + balanced)
        stages.append(entry)
    slow = max(s["stage_ms"] for s in stages)
    bounds["serial_estimate"] = dict(
        prior_tokens=start,
        chip_tflops=chip_tflops,
        dram_gbs=dram_gbs,
        link_gbs=25,
        gdp_arithmetic_ms=scan_ms,
        gdp_spill_ms=spill_ms,
        stages=stages,
        sustained_ceiling=CHUNK * 1000 / slow,
        slow_stage_ms=slow,
    )
    if all("balanced_ms_no_dispatch" in row for row in stages):
        best = max(row["balanced_ms_no_dispatch"] for row in stages)
        bounds["serial_estimate"]["balanced_ceiling_no_dispatch"] = CHUNK * 1000 / best
        bounds["active_dram"] = _active_dram(bounds["stages"], work, dram_gbs)
    return bounds


def _head_dispatch(row):
    """Compare the gate clocks with a contiguous interval on the same chip.

    The profiler's clocks have independent origins. The recorded span includes
    the local gap between the end of the head and the start of dispatch.
    Clip each dispatch duration to the timing gate, preserving every other
    local interval. This sensitivity calculation cannot predict changed
    cross-chip dependencies or replace a rerun of the full trace.
    """
    samples = []
    profile = row["owner_profile"]
    chips = profile["chips"]
    assignments = row["assignments_per_chip"]
    if len(chips) != 16 or len(set(chips)) != 16 or len(assignments) != 16 or len(profile["replays"]) != 5:
        raise ValueError("Expected five head and dispatch windows on 16 owners")
    for index, entry in enumerate(profile["replays"]):
        spans = entry.get("head_dispatch_ns", ())
        if len(spans) != 16 or not all(isinstance(ns, int) and ns > 0 for ns in spans):
            raise ValueError("Missing or malformed head and dispatch span")
        head, dispatch = (entry["by_owner_ns"][k] for k in ("moe_head", "sparse_dispatch_2d"))
        for key, durations in (("moe_head", head), ("sparse_dispatch_2d", dispatch)):
            if (
                len(durations) != 16
                or not all(isinstance(ns, int) and ns > 0 for ns in durations)
                or max(durations) != round(row["op_samples_ns"][key][index])
            ):
                raise ValueError(f"Owner times disagree with {key} gate")
        if any(p < h + d for p, h, d in zip(spans, head, dispatch, strict=True)):
            raise ValueError("Head and dispatch span shorter than the sum of its kernels")
        gate_ns = 1000 * MOE_US["sparse_dispatch_2d"]
        clipped = [p - max(0, d - gate_ns) for p, d in zip(spans, dispatch, strict=True)]
        slow_head = head.index(max(head))
        slow_dispatch = dispatch.index(max(dispatch))
        longest = spans.index(max(spans))
        samples.append(
            dict(
                head_chip=chips[slow_head],
                head_load=assignments[slow_head],
                dispatch_chip=chips[slow_dispatch],
                dispatch_load=assignments[slow_dispatch],
                critical_chip=chips[longest],
                span_us=max(spans) / 1000,
                dispatch_at_gate_span_us=max(clipped) / 1000,
                dispatch_after_longest_head_us=dispatch[slow_head] / 1000,
                independent_minus_span_us=(max(head) + max(dispatch) - max(spans)) / 1000,
            )
        )
    baseline_us = median(x["span_us"] for x in samples)
    at_gate_us = median(x["dispatch_at_gate_span_us"] for x in samples)
    return dict(
        cases=samples,
        span_us=baseline_us,
        dispatch_at_gate_span_us=at_gate_us,
        dispatch_at_gate_saved_us=baseline_us - at_gate_us,
        independent_minus_span_us=median(x["independent_minus_span_us"] for x in samples),
        peak_load_at_longest_head=sum(x["head_load"] == max(assignments) for x in samples),
        different_chips=sum(x["head_chip"] != x["dispatch_chip"] for x in samples),
    )


def _moe_window(row):
    """Compare tail entry and exit within each four-chip TP row.

    Durations start at each chip's own head. They include local gaps,
    never subtract timestamps from different clocks, and do not capture
    relative head start times. The spread is a diagnostic, not wait time.
    """
    profile = row["owner_profile"]
    chips = profile["chips"]

    def spreads(times):
        return (np.ptp(np.reshape(times, (4, 4)), axis=1) / 1000).tolist()

    samples = []
    for index, replay in enumerate(profile["replays"]):
        gaps = replay.get("expert_gaps_ns", ())
        if (
            not isinstance(gaps, list)
            or len(gaps) != 16
            or any(
                not isinstance(g, list) or len(g) != 2 or any(type(ns) is not int or ns < 0 for ns in g) for g in gaps
            )
        ):
            raise ValueError("Expected a pair of local expert gaps on every chip")
        head = replay["head_dispatch_ns"]
        combine = replay["by_owner_ns"]["routed_experts_combine"]
        tail = replay["by_owner_ns"].get("moe_tail", ())
        if (
            not isinstance(tail, list)
            or len(tail) != 16
            or any(type(ns) is not int or ns <= 0 for ns in (*tail, *combine))
            or max(tail) != round(row["op_samples_ns"]["moe_tail"][index])
        ):
            raise ValueError("Owner times disagree with moe_tail gate")
        enter = [h + c + sum(g) for h, c, g in zip(head, combine, gaps, strict=True)]
        end = [v + t for v, t in zip(enter, tail, strict=True)]
        last = end.index(max(end))
        longest = tail.index(max(tail))

        # Hold all other per-chip durations fixed. Re-select the longest
        # window after each change. These estimates cannot predict how
        # different arrival times would affect a collective.
        dispatch = replay["by_owner_ns"]["sparse_dispatch_2d"]
        early = [max(0, d - MOE_US["sparse_dispatch_2d"] * 1000) for d in dispatch]
        late = [max(0, t - MOE_US["moe_tail"] * 1000) for t in tail]

        def adjusted_us(savings):
            return max(t - saved for t, saved in zip(end, savings, strict=True)) / 1000

        samples.append(
            dict(
                critical_chip=chips[last],
                max_tail_chip=chips[longest],
                critical_tail_us=tail[last] / 1000,
                critical_dispatch_us=dispatch[last] / 1000,
                critical_gap_us=sum(gaps[last]) / 1000,
                dispatch_at_gate_us=adjusted_us(early),
                tail_at_gate_us=adjusted_us(late),
                both_at_gate_us=adjusted_us(a + b for a, b in zip(early, late, strict=True)),
                combine_10pct_shorter_us=adjusted_us(c / 10 for c in combine),
                entry_spread_us=spreads(enter),
                exit_spread_us=spreads(end),
                span_us=end[last] / 1000,
                independent_excess_us=(max(enter) + tail[longest] - end[last]) / 1000,
            )
        )
    span_us = median(s["span_us"] for s in samples)
    return dict(
        cases=samples,
        different_chips=sum(s["critical_chip"] != s["max_tail_chip"] for s in samples),
        span_us=span_us,
        fixed_duration_savings_us={
            key: span_us - median(s[f"{key}_us"] for s in samples)
            for key in ("dispatch_at_gate", "tail_at_gate", "both_at_gate", "combine_10pct_shorter")
        },
        critical_tail_us=median(s["critical_tail_us"] for s in samples),
        peak_entry_spread_us=median(max(s["entry_spread_us"]) for s in samples),
        peak_exit_spread_us=median(max(s["exit_spread_us"]) for s in samples),
        independent_excess_us=median(s["independent_excess_us"] for s in samples),
    )


def _isolated_weight_rate(row):
    """Use only the owner map saved by this invocation of the profiler."""
    profile = row["owner_profile"]
    chips = profile["chips"]
    active = row["active_per_chip"]
    if (
        len(active) != 16
        or sum(active) != row["active"]
        or max(active) != row["max_active"]
        or len(chips) != 16
        or len(profile["replays"]) != 5
        or row.get("down_ksplit") != 8
        or row.get("down_workers") != 48
    ):
        raise ValueError("Inconsistent Flash weight owners")
    samples = []
    name = "routed_experts_combine"
    for entry, gate in zip(profile["replays"], row["op_samples_ns"][name], strict=True):
        durations = entry["by_owner_ns"][name]
        if len(durations) != 16 or max(durations) != round(gate):
            raise ValueError("Isolated owner times disagree with the combine gate")
        samples.append({chip: t / 1000 for chip, t in zip(chips, durations, strict=True)})
    return peak_weight_rate(
        active,
        samples,
        owner_chips=chips,
        corrected_active=row.get("corrected_active_per_chip"),
        correction_blocks=row.get("up_residual_k_blocks", 6),
        down_blocks=row.get("down_residual_k_blocks", 0),
    )


def _check_moe_samples(row, key):
    for name in MOE_US:
        ns = row["op_samples_ns"][name]
        if (
            len(ns) != 5
            or not all(math.isfinite(t) and t > 0 for t in ns)
            or not math.isclose(median(ns) * 1e-3, row["op_us"][name])
        ):
            raise ValueError(f"Invalid MoE samples for {name} at {key}")
    if row["picks"] != 10 * CHUNK or not 0 <= row["matched"] <= row["picks"]:
        raise ValueError(f"Wrong number of routed assignments at {key}")


def report(cfg, top, bottom, *, moe_start=None, records=None):
    """Require a full 168-case suite or all 36 MoE layers for one specified chunk."""
    moe_only = moe_start is not None
    if moe_only:
        moe_fixture_starts(moe_start)
    samples, sources = {}, {}
    native = []
    payload = None
    misses, raw, packed, owners = [], [], [], {}
    head_gather = None
    pin_two = None
    balanced = None
    calibrated = None
    conversion = None
    gather_qkv = None
    gdp = None
    for rank, rows in enumerate((top, bottom)):
        if moe_only:
            want = {(block, i, moe_start) for block, i in block_cases(cfg, rank) if block == "moe"}
        else:
            want = {
                (block, i, start)
                for block, i in block_cases(cfg, rank)
                for start in (TRACE_US[block] if block in {"gdp", "dsa"} else (0,))
            }
        for row in rows:
            key = block, layer, start = row["block"], row["layer"], row["start"]
            if key not in want or row["tokens"] != CHUNK:
                raise ValueError(f"Duplicate, unexpected or wrong-stage case {key} on rank {rank}")
            want.remove(key)
            if not row["source"] or sources.setdefault(layer, row["source"]) != row["source"]:
                raise ValueError(f"Inconsistent input for layer {layer}")
            # Prefix sweeps of GDP and DSA seed state around the original
            # activation. An MoE continuation uses a new activation record.
            if records is not None:
                source_key = f"{start if block == 'moe' else 0}-L{layer}"
                if records.get(source_key) != row["source"]:
                    raise ValueError(f"Replay input mismatch for {source_key}")
            if payload is None:
                payload = row["fabric_payload_bytes"]
            if payload <= 0 or payload != row["fabric_payload_bytes"]:
                raise ValueError(f"Inconsistent fabric payload at {key}")
            times = row["replay_ms"]
            if len(times) != 15 or not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError(f"Invalid trace samples at {key}")
            if not math.isclose(median(times), row["trace_median_ms"]):
                raise ValueError(f"Trace median disagrees with samples at {key}")
            samples[key] = (rank, median(times))
            native.append(row)
            for metric, value, limit in budget_samples(row):
                if value > limit:
                    misses.append(dict(case=key, metric=metric, us=value, limit_us=limit))
            if (moe_only or start == 0) and not _parity(row):
                raw.append(key)
            if block == "dsa":
                schedule = row.get("gather_qkv", False)
                if not isinstance(schedule, bool) or (gather_qkv is not None and gather_qkv != schedule):
                    raise ValueError("Mixed or invalid DSA QKV projection")
                gather_qkv = schedule
                if schedule:
                    _qkv_pair(row, key)
            if block == "gdp":
                gdp = _gdp_settings(row, gdp)
            if block == "moe":
                # Historical captures always use a separate shared-input gather.
                gathered = row.get("moe_head_gather", False)
                if not isinstance(gathered, bool) or (head_gather is not None and gathered != head_gather):
                    raise ValueError("Mixed or invalid MoE shared-input gather")
                head_gather = gathered
                pinned = row.get("pin_two_experts", False)
                if not isinstance(pinned, bool) or (pin_two is not None and pinned != pin_two):
                    raise ValueError("Mixed or invalid MoE expert schedules")
                if pinned and (row.get("down_ksplit") != 8 or row.get("down_workers") != 48):
                    raise ValueError("Two-expert schedule needs the 48-worker split-down plan")
                pin_two = pinned
                placement = row.get("balanced_experts", False)
                if not isinstance(placement, bool) or (balanced is not None and balanced != placement):
                    raise ValueError("Mixed or invalid MoE expert placements")
                balanced = placement
                trial = "calibration_sha256" in row
                if calibrated is not None and trial != calibrated:
                    raise ValueError("Mixed standard and calibrated MoE weights")
                if trial and not re.fullmatch("[0-9a-f]{64}", row["calibration_sha256"]):
                    raise ValueError("Invalid MoE calibration digest")
                method = row.get("routed_conversion", "plain")
                pair = (
                    PAIR_BLOCKS.get(method.removesuffix("-v1"))
                    if isinstance(method, str) and method.endswith("-v1")
                    else None
                )
                if (not pair and method not in ("plain", "projected-v1", "half-w1-v1")) or (
                    conversion is not None and method != conversion
                ):
                    raise ValueError("Mixed or invalid MoE conversion")
                if method != "plain" and (trial or "routed_sha256" not in row):
                    raise ValueError("Projected MoE conversion requires a weight digest without calibration")
                conversion = method
                if "routed_sha256" in row and not (
                    (trial or method != "plain")
                    and isinstance(row["routed_sha256"], str)
                    and re.fullmatch("[0-9a-f]{64}", row["routed_sha256"])
                ):
                    raise ValueError("Invalid fitted MoE weight digest")
                calibrated = trial
                half = method == "half-w1-v1"
                if half and (row.get("up_residual_experts") != 32 or row.get("up_residual_k_blocks") != 3):
                    raise ValueError("Half W1 requires three blocks on all 32 local experts")
                if pair:
                    if (
                        row.get("up_residual_experts") != 32
                        or (row.get("up_residual_k_blocks"), row.get("down_residual_k_blocks")) != pair
                    ):
                        raise ValueError("Both projections require the declared correction blocks on every expert")
                elif "down_residual_k_blocks" in row:
                    raise ValueError("Unexpected down correction blocks")
                if not (half or pair) and row.get("up_residual_k_blocks", 6) != 6:
                    raise ValueError("Expected full-width W1 corrections")
                if any(
                    k in row
                    for k in (
                        "up_residual_experts",
                        "up_residual_k_blocks",
                        "corrected_experts",
                        "corrected_active_per_chip",
                        "corrected_tiles_per_chip",
                        "extra_weight_bytes_per_chip",
                    )
                ):
                    k = row.get("up_residual_experts")
                    ids = row.get("corrected_experts", [])
                    if not (
                        (trial or half or pair)
                        and type(k) is int
                        and 0 < k <= 32
                        and row.get("remapped_slots") is True
                        and isinstance(ids, list)
                        and len(ids) == 16
                        and all(isinstance(owner, list) and len(owner) == k for owner in ids)
                        and all(type(e) is int and 0 <= e < 512 for owner in ids for e in owner)
                        and len({e for owner in ids for e in owner}) == 16 * k
                    ):
                        raise ValueError("Invalid corrected W1 placement or calibration")
                if row.get("routed_weight_format", "bfloat4_b") != "bfloat4_b":
                    raise ValueError("Expected BFP4_B routed weights")
                if not _parity(row, "packed_"):
                    packed.append(layer)
                _check_moe_samples(row, key)
                owners[layer] = row
        if want:
            raise ValueError(f"Missing {len(want)} cases on rank {rank}")

    estimates = []
    # The per-prefix stage sums combine independent measurements. Exclude operations
    # outside the four isolated families, including sockets and residual writes.
    for prefix in () if moe_only else TRACE_US["dsa"]:
        starts = dict(gdp=1600 if prefix else 0, dsa=prefix, ffn=0, moe=0)
        stages = [{kind: 0.0 for kind in starts} for _ in range(2)]
        for (kind, _, start), (rank, time_ms) in samples.items():
            if start == starts[kind]:
                stages[rank][kind] += time_ms
        totals = [sum(stage.values()) for stage in stages]
        estimates.append(
            dict(
                dsa_prefix=prefix,
                gdp_start=starts["gdp"],
                components_ms=stages,
                stage_ms=totals,
                block_only_tps=1000 * CHUNK / max(totals),
            )
        )
    moe_times = [t for (b, _, _), (_, t) in samples.items() if b == "moe"]
    spill = 0 if (gdp or _GDP_DEFAULTS)["gdp_placement"] == "resident" else KDA_SPILL_MIB
    bounds = owner_schedule(owners, kda_spill_mib=spill)
    # Older logs have neither the owner map nor individual kernel times.
    # Never reuse an ID order from a different run or tray.
    if any("owner_profile" in r for r in owners.values()):
        if not all("owner_profile" in r for r in owners.values()):
            raise ValueError("Missing isolated owner profiles")
        replays = [x for r in owners.values() for x in r["owner_profile"]["replays"]]
        windows = any("expert_gaps_ns" in x for x in replays)
        spans = windows or any("head_dispatch_ns" in x for x in replays)
        for stage in bounds["stages"]:
            for work in stage["layers"]:
                row = owners[work["layer"]]
                work["peak_weight_rate"] = _isolated_weight_rate(row)
                if spans:
                    work["head_dispatch"] = _head_dispatch(row)
                if windows:
                    work["moe_window"] = _moe_window(row)
    if moe_only:
        # Use the same owner model, without extrapolating a full-stage rate
        # from MoE alone. Program medians can come from different chips.
        bounds = dict(stages=[dict(rank=s["rank"], layers=s["layers"]) for s in bounds["stages"]])
        for stage in bounds["stages"]:
            for work in stage["layers"]:
                measured = owners[work["layer"]]
                work.update(
                    trace_ms=measured["trace_median_ms"],
                    op_us=measured["op_us"],
                    original_passed=_parity(measured),
                    stored_passed=_parity(measured, "packed_"),
                )
    return dict(
        fabric_payload_bytes=payload,
        moe_head_gather=head_gather,
        pin_two_experts=pin_two,
        balanced_experts=balanced,
        calibrated_weights=calibrated,
        routed_conversion=conversion,
        up_residual_experts={i: r["up_residual_experts"] for i, r in owners.items() if "up_residual_experts" in r},
        gather_qkv=gather_qkv,
        **(gdp or dict.fromkeys(_GDP_DEFAULTS)),
        moe_start=moe_start if moe_only else 0,
        moe_trace_median_ms=median(moe_times),
        moe_stage_sums_ms=[
            sum(t for (b, _, _), (rank, t) in samples.items() if b == "moe" and rank == r) for r in (0, 1)
        ],
        router_matches={i: dict(matched=m["matched"], picks=m["picks"]) for i, m in owners.items()},
        reference_timings=reference_timings(native),
        trace_spread=[
            dict(block=block, rank=rank, start=start, calls=len(rows), **_trace_band(rows))
            for (block, rank, start), rows in sorted(_trace_groups(cfg, native).items())
        ],
        timing_cases=len(samples),
        timing_passes=len(samples) - len({x["case"] for x in misses}),
        overruns=misses,
        first_chunk_passes=None if moe_only else sum(start == 0 for _, _, start in samples) - len(raw),
        original_moe_passes=len(owners) - sum(b == "moe" for b, _, _ in raw),
        raw_failures=raw,
        stored_moe_passes=len(owners) - len(packed),
        stored_moe_failures=packed,
        estimates=estimates,
        owner_roofline=bounds,
    )


def _split_summary(rows):
    """Compare the largest of three overlapping lower bounds with experts plus combine.

    The ratio is a model diagnostic. It is neither a bandwidth counter nor a
    fraction of total forward time. Older profiles lack per-owner tile counts.
    """
    limits = dict(dram=0, w1=0, w2=0, tie=0)
    ratios, floors, elapsed = [], [], []
    for row in rows:
        work = row.get("split_floor_us")
        if work is None:
            continue
        floor = max(work.values())
        names = [key for key, value in work.items() if math.isclose(value, floor, rel_tol=1e-12)]
        limits[names[0] if len(names) == 1 else "tie"] += 1
        measured = row["op_us"]["routed_experts_combine"]
        if not math.isfinite(measured) or measured <= 0:
            raise ValueError("Invalid measured experts and combine duration")
        floors.append(floor)
        elapsed.append(measured)
        ratios.append(floor / measured)
    return dict(
        calls=len(floors),
        largest_floor=limits,
        floor_median_us=median(floors) if floors else None,
        experts_combine_median_us=median(elapsed) if elapsed else None,
        median_floor_fraction=median(ratios) if ratios else None,
    )


def moe_sweep(cfg, top, bottom, *, start, chunks, records, extra_starts=()):
    """Match every B1 layer at each requested offset, independent of log order."""
    offsets = [*moe_fixture_starts(start, chunks)]
    for offset in extra_starts:
        if offset in offsets:
            raise ValueError("Duplicate MoE offset in comparison")
        offsets.extend(moe_fixture_starts(offset))
    if records is None:
        raise ValueError("A multi-chunk sweep needs the replay manifest to verify each layer input")
    groups = {s: ([], []) for s in offsets}
    configuration = {}
    for rank, rows in enumerate((top, bottom)):
        for row in rows:
            offset = row["start"]
            if offset not in groups:
                raise ValueError(f"Unexpected MoE start {offset}")
            layer = row["layer"]
            settings = tuple(
                row.get(key)
                for key in (
                    "combine_landing",
                    "routed_weight_format",
                    "down_ksplit",
                    "down_workers",
                    "calibration_sha256",
                    "routed_conversion",
                    "routed_sha256",
                    "up_residual_experts",
                    "up_residual_k_blocks",
                    "down_residual_k_blocks",
                    "corrected_experts",
                )
            )
            if configuration.setdefault(layer, settings) != settings:
                raise ValueError(f"Mixed MoE configuration for layer {layer}")
            groups[offset][rank].append(row)

    # Each individual report enforces stage, shape, samples, routing and the original gates.
    reports = [report(cfg, *groups[s], moe_start=s, records=records) for s in offsets]
    if len({part["reference_timings"]["moe_perf_barrier"] for part in reports}) != 1:
        raise ValueError("Inconsistent MoE profiling barriers across chunks")
    if len({part["moe_head_gather"] for part in reports}) != 1:
        raise ValueError("Mixed MoE shared-input gather across chunks")
    if len({part["pin_two_experts"] for part in reports}) != 1:
        raise ValueError("Mixed MoE expert schedules across chunks")
    if len({part["balanced_experts"] for part in reports}) != 1:
        raise ValueError("Mixed MoE expert placements across chunks")
    payloads = {part["fabric_payload_bytes"] for part in reports}
    if len(payloads) != 1:
        raise ValueError("Inconsistent fabric payload across chunks")
    by_layer = {}
    for part in reports:
        for stage in part["owner_roofline"]["stages"]:
            for work in stage["layers"]:
                by_layer.setdefault(work["layer"], []).append(work)
    rows = [work for layer in by_layer.values() for work in layer]
    spans = []
    for layer, calls in sorted(by_layer.items()):
        times = [call["trace_ms"] for call in calls]
        spans.append(
            dict(
                layer=layer,
                trace_ms=times,
                range_us=1000 * (max(times) - min(times)),
                active_peak=[call["peak"] for call in calls],
                tile_peak=[call["peak_tiles"] for call in calls],
                tail_us=[call["op_us"]["moe_tail"] for call in calls],
            )
        )
    gates = {name: 0 for name in ("trace", *MOE_US)}
    for part in reports:
        for miss in part["overruns"]:
            gates[miss["metric"]] += 1
    return dict(
        starts=list(offsets),
        moe_head_gather=reports[0]["moe_head_gather"],
        pin_two_experts=reports[0]["pin_two_experts"],
        balanced_experts=reports[0]["balanced_experts"],
        calibrated_weights=reports[0]["calibrated_weights"],
        routed_conversion=reports[0]["routed_conversion"],
        up_residual_experts=reports[0]["up_residual_experts"],
        fabric_payload_bytes=payloads.pop(),
        timing_cases=len(rows),
        timing_passes=sum(part["timing_passes"] for part in reports),
        misses_by_metric=gates,
        original_moe_passes=sum(part["original_moe_passes"] for part in reports),
        stored_moe_passes=sum(part["stored_moe_passes"] for part in reports),
        moe_trace_median_ms=median(row["trace_ms"] for row in rows),
        program_medians_us={name: median(row["op_us"][name] for row in rows) for name in MOE_US},
        weight_above_math=sum(row["weight_ms"] > row["compute_ms"] for row in rows),
        split_floor=_split_summary(rows),
        split_floor_by_start=[
            dict(
                start=start,
                **_split_summary([work for stage in part["owner_roofline"]["stages"] for work in stage["layers"]]),
            )
            for start, part in zip(offsets, reports, strict=True)
        ],
        matched_layers=spans,
        chunks=reports,
    )


def _match_execution(plain, converted, *, placement=False):
    """Allow either a physical-slot remap or a weight conversion, never both."""
    key = (plain["layer"], plain["start"])
    if placement:
        if any(
            row.get("balanced_experts") is not flag or row.get("remapped_slots") is not flag
            for row, flag in ((plain, False), (converted, True))
        ):
            raise ValueError(f"Expected original and remapped expert slots at {key}")
        # Physical picks, link traffic, padding and per-chip loads can change.
        # Ordered checkpoint IDs, routing coefficients and outputs must agree.
        extra = ("output_sha256",)
        fixed_placement_fields = ()
    else:
        extra = ("topk_sha256",)
        fixed_placement_fields = (
            "balanced_experts",
            "dispatch_traffic",
            "assignments_per_chip",
            "active_per_chip",
            "tiles_per_chip",
        )
    for field in ("logical_topk_sha256", "router_weights_sha256", *extra):
        digest = plain.get(field)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or digest != converted.get(field):
            raise ValueError(f"Missing or mismatched {field} at {key}")
    for field in (
        "source",
        "combine_landing",
        "down_ksplit",
        "down_workers",
        "pin_two_experts",
        "moe_head_gather",
        "fabric_payload_bytes",
        "matched",
        *fixed_placement_fields,
    ):
        if plain.get(field) is None or plain[field] != converted.get(field):
            raise ValueError(f"Missing or mismatched {field} at {key}")
    if not plain.get("dispatch_traffic") or not converted.get("dispatch_traffic"):
        raise ValueError(f"Missing dispatch traffic at {key}")
    for r in (plain, converted):
        if (
            r.get("routed_weight_format") != "bfloat4_b"
            or r.get("moe_perf_barrier") is not True
            or r.get("accuracy_precision") != "fp64"
        ):
            raise ValueError(f"Expected synchronized BFP4_B calls with FP64 scores at {key}")
    return key


def _matched_conversion(plain, converted):
    key = _match_execution(plain, converted)
    for r in (plain, converted):
        if not math.isfinite(r.get("conversion_nrmse", math.nan)) or r["conversion_nrmse"] < 0:
            raise ValueError(f"Expected synchronized BFP4_B calls with FP64 scores at {key}")
    return dict(
        layer=key[0],
        start=key[1],
        original_nrmse=[r["nrmse"] for r in (plain, converted)],
        stored_nrmse=[r["packed_nrmse"] for r in (plain, converted)],
        conversion_nrmse=[r["conversion_nrmse"] for r in (plain, converted)],
        trace_ms=[r["trace_median_ms"] for r in (plain, converted)],
        added_us=1000 * (converted["trace_median_ms"] - plain["trace_median_ms"]),
        extra_weight_bytes_per_chip=converted.get("extra_weight_bytes_per_chip", 0),
    )


def compare_conversion(cfg, trial, baseline, *, start, chunks, records, extra_starts=()):
    """Match all 36 routed layers at every offset to a plain BFP4_B replay."""

    def collect(stages):
        top, bottom = (list(rows) for rows in stages)
        summary = moe_sweep(cfg, top, bottom, start=start, chunks=chunks, records=records, extra_starts=extra_starts)
        return summary, {(row["start"], row["layer"]): row for row in top + bottom}

    control, old = collect(baseline)
    candidate, new = collect(trial)
    if (
        control["routed_conversion"] != "plain"
        or candidate["routed_conversion"] == "plain"
        or control["calibrated_weights"]
        or candidate["calibrated_weights"]
    ):
        raise ValueError("Expected a plain control and a checkpoint-only conversion")
    matches = [_matched_conversion(old[key], new[key]) for key in sorted(old)]
    # The three errors use different reference norms. Count threshold crossings directly.
    over = [v for v in new.values() if v["conversion_nrmse"] > MAX_NRMSE]
    return dict(
        control=control,
        converted=candidate,
        replay_comparison=_compare_traces(cfg, ((old[k], new[k]) for k in sorted(old))),
        matched=matches,
        calls=len(matches),
        improved=sum(row["original_nrmse"][1] < row["original_nrmse"][0] for row in matches),
        median_added_us=median(row["added_us"] for row in matches),
        original_and_stored_passes=sum(_parity(r) and _parity(r, "packed_") for r in new.values()),
        conversion_over_limit=len(over),
        original_failures_already_over_limit=sum(not _parity(v) for v in over),
    )


def compare_serving(cfg, trial, baseline, *, start, chunks, records, extra_starts, placement=False):
    """Compare conversion or placement on matched serving logs, without assuming stored-weight parity."""
    if start != 0 or chunks != 3 or tuple(extra_starts) != (53760,):
        raise ValueError("Serving comparison needs the three initial calls and the independent call at 53760")
    offsets = [*moe_fixture_starts(start, chunks), *extra_starts]

    def collect(stages, mode):
        rows = {}
        for rank, stream in zip(range(2), stages, strict=True):
            expected = {(i, s) for i in moe_layers(cfg, rank) for s in offsets}
            for row in stream:
                key = layer, offset = row["layer"], row["start"]
                if key not in expected or row["block"] != "moe" or row["tokens"] != CHUNK:
                    raise ValueError(f"Duplicate, unexpected or wrong-stage MoE {key} on rank {rank}")
                expected.remove(key)
                if not row["source"] or row["source"] != records.get(f"{offset}-L{layer}"):
                    raise ValueError(f"Replay input mismatch at {key}")
                if (
                    row.get("serving_conversion") != mode
                    or row.get("routed_conversion") != CHECKPOINT_CONVERSIONS.get(mode)
                    or row.get("relay_requested") is not True
                    or row.get("fabric_payload_bytes") != FlashConfig.FABRIC_PAYLOAD_SIZE
                    or row.get("down_ksplit") != 8
                    or row.get("pin_two_experts") is not True
                    or any(
                        row.get(k)
                        for k in (
                            "extra_weight_bytes_per_chip",
                            "calibration_sha256",
                            "up_residual_experts",
                            "down_residual_k_blocks",
                        )
                    )
                    or not re.fullmatch("[0-9a-f]{64}", row.get("output_sha256", ""))
                ):
                    raise ValueError(f"Unexpected {mode} serving configuration at {key}")
                _check_moe_samples(row, key)
                trace_us = next(budget_samples(row))[1]
                if not math.isclose(trace_us / 1000, row["trace_median_ms"]):
                    raise ValueError(f"Trace median disagrees with samples at {key}")
                rows[key] = row
            if expected:
                raise ValueError(f"Missing {len(expected)} serving cases on rank {rank}")
        return rows

    old = collect(baseline, "projected" if placement else "plain")
    new = collect(trial, "projected")
    pairs = [(old[key], new[key]) for key in sorted(old)]
    for plain, projected in pairs:
        _match_execution(plain, projected, placement=placement)
    result = _compare_traces(cfg, pairs, serving=True)
    result["comparison"] = "placement" if placement else "conversion"
    result.update(
        control_passes=sum(_parity(r) for r in old.values()),
        control_timing_passes=sum(all(v <= limit for _, v, limit in budget_samples(r)) for r in old.values()),
        improved=sum(b["nrmse"] < a["nrmse"] for a, b in pairs),
        median_added_us=median(1000 * (b["trace_median_ms"] - a["trace_median_ms"]) for a, b in pairs),
        accuracy_misses=[(k, v["nrmse"], v["pcc"]) for k, v in sorted(new.items()) if not _parity(v)],
    )
    return result


def _conversion_inputs(replay, tail, start, chunks):
    """Use the held-out prompt's own record hashes for its last retained chunk."""
    from .stored_replay import ORIGINAL_PROFILE

    primary = json.loads((replay / "manifest.json").read_text())
    offsets = moe_fixture_starts(start, chunks)
    if (
        primary["profile"] != ORIGINAL_PROFILE
        or primary["chunk_size"] != CHUNK
        or offsets[-1] + CHUNK > len(primary["tokens"])
        or start < primary.get("layer_record_start", 0)
    ):
        raise ValueError("Expected complete chunks from an original MoE replay")
    records = primary["records"].copy()
    if tail is None:
        return records, ()
    other = json.loads((tail / "manifest.json").read_text())
    last = len(other["tokens"]) - CHUNK
    if (
        other["profile"] != ORIGINAL_PROFILE
        or other["chunk_size"] != CHUNK
        or other["inputs"] != primary["inputs"]
        or other.get("layer_record_start", 0) > last
        or last in offsets
    ):
        raise ValueError("Expected a distinct held-out MoE offset for the same original checkpoint")
    # The two prompts can share earlier offsets. Never fall back to the
    # first prompt if a requested record is missing from the second.
    prefix = f"{last}-L"
    records = {k: v for k, v in records.items() if not k.startswith(prefix)}
    records.update({k: v for k, v in other["records"].items() if k.startswith(prefix)})
    return records, (last,)


def compare_moe(cfg, trial, baseline, *, start, chunks, records):
    """Change one feature. Match outputs and ordered routes before comparing latency."""

    def collect(stages):
        stages = [list(rows) for rows in stages]
        run = moe_sweep(cfg, *stages, start=start, chunks=chunks, records=records)
        return run, {(row["start"], row["layer"]): row for stage in stages for row in stage}

    candidate, new = collect(trial)
    control, old = collect(baseline)
    modes = {
        "moe_head_gather": ("paired", "separate"),
        "pin_two_experts": ("two", "single"),
        "balanced_experts": ("balanced", "original"),
    }
    changed = [key for key in modes if candidate[key] != control[key]]
    if len(changed) != 1 or not candidate[changed[0]]:
        raise ValueError("Enable exactly one new MoE shared-input gather mode, expert schedule or placement")
    feature = changed[0]
    pin = feature == "pin_two_experts"
    balance = feature == "balanced_experts"
    trial_name, control_name = modes[feature]
    comparisons = []
    for key, before in sorted(old.items()):
        after = new[key]
        if (
            before.get("up_residual_experts") != after.get("up_residual_experts")
            or before.get("up_residual_k_blocks", 6) != after.get("up_residual_k_blocks", 6)
            or before.get("down_residual_k_blocks", 0) != after.get("down_residual_k_blocks", 0)
            or before.get("corrected_experts") != after.get("corrected_experts")
        ):
            raise ValueError(f"Mismatched W1 correction at {key}")
        if before.get("calibration_sha256") != after.get("calibration_sha256"):
            raise ValueError(f"Mismatched MoE calibration at {key}")
        if before.get("routed_conversion", "plain") != after.get("routed_conversion", "plain"):
            raise ValueError(f"Mismatched MoE conversion at {key}")
        if before.get("routed_sha256") != after.get("routed_sha256"):
            raise ValueError(f"Mismatched fitted MoE weights at {key}")
        if before.get("moe_perf_barrier") != after.get("moe_perf_barrier"):
            raise ValueError(f"Mismatched MoE barrier at {key}")
        if pin and ("dispatch_traffic" not in before or before.get("pin_two_experts") is not False):
            raise ValueError(f"Missing device routes or single-expert control at {key}")
        if balance:
            # The physical expert numbers, per-owner traffic and padded tile counts
            # can change. Each token must keep its ordered checkpoint ids and weights.
            if not all(row.get("dispatch_traffic") for row in (before, after)):
                raise ValueError(f"Missing device routes at {key}")
            route_keys = ("logical_topk_sha256", "router_weights_sha256")
        else:
            if before.get("dispatch_traffic") != after.get("dispatch_traffic"):
                raise ValueError(f"Mismatched dispatch traffic at {key}")
            route_keys = ("topk_sha256",)
        for name in (*route_keys, "output_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", before.get(name, "")):
                raise ValueError(f"Missing {name} at {key}")
        for name in (
            "fabric_payload_bytes",
            "routed_weight_format",
            "combine_landing",
            "down_ksplit",
            "down_workers",
            *route_keys,
            "output_sha256",
            *(("assignments_per_chip", "tiles_per_chip") if not balance else ()),
        ):
            if name not in before or before[name] != after.get(name):
                raise ValueError(f"Mismatched {name} at {key}")
        comparisons.append(
            dict(
                start=key[0],
                layer=key[1],
                **{
                    control_name + "_us": 1000 * before["trace_median_ms"],
                    trial_name + "_us": 1000 * after["trace_median_ms"],
                },
                saved_us=1000 * (before["trace_median_ms"] - after["trace_median_ms"]),
                head_delta_us=after["op_us"]["moe_head"] - before["op_us"]["moe_head"],
                dispatch_delta_us=after["op_us"]["sparse_dispatch_2d"] - before["op_us"]["sparse_dispatch_2d"],
                combine_delta_us=after["op_us"]["routed_experts_combine"] - before["op_us"]["routed_experts_combine"],
            )
        )
    return dict(
        replay_comparison=_compare_traces(cfg, ((old[k], new[k]) for k in sorted(old))),
        calls=len(comparisons),
        faster=sum(row["saved_us"] > 0 for row in comparisons),
        median_saved_us=median(row["saved_us"] for row in comparisons),
        matched=comparisons,
        feature=feature,
        **{control_name: control, trial_name: candidate},
    )


def _profile_time(row, key):
    """Keep the seven-sample program split and the fifteen-replay trace on their own clocks."""
    device, programs = row["device_us"], row["programs_us"]
    label = row["block"].upper()
    if (
        len(device) != 7
        or not all(math.isfinite(t) and t > 0 for t in (*device, *programs.values()))
        or not math.isclose(sum(programs.values()), median(device))
    ):
        raise ValueError(f"Invalid {label} device profile at {key}")
    _, trace, limit = next(budget_samples(row))
    if not math.isclose(trace, 1000 * row["trace_median_ms"]):
        raise ValueError(f"Invalid {label} trace median at {key}")
    return dict(trace_us=trace, limit_us=limit, device_us=median(device))


def _attention_rows(cfg, stages, records, block):
    label = block.upper()
    stages = tuple(stages)
    if len(stages) != 2:
        raise ValueError(f"Expected both 4x4 stages for {label}")
    for rank, rows in enumerate(stages):
        want = {(i, start) for kind, i in block_cases(cfg, rank) if kind == block for start in TRACE_US[block]}
        for row in rows:
            key = layer, start = row["layer"], row["start"]
            if row["block"] != block or key not in want or row["tokens"] != CHUNK:
                raise ValueError(f"Duplicate, unexpected or wrong-stage {label} case {key} on rank {rank}")
            want.remove(key)
            if not row["source"] or row["source"] != records.get(f"0-L{layer}"):
                raise ValueError(f"{label} activation mismatch at {key}")
            yield key, row
        if want:
            raise ValueError(f"Missing {len(want)} {label} cases on rank {rank}")


def scan_sweep(cfg, candidate, control, *, records):
    """Change one GDP setting at a time over 40 layers and both starts."""

    def collect(stages):
        settings = None
        cases = {}
        for key, row in _attention_rows(cfg, stages, records, "gdp"):
            settings = _gdp_settings(row, settings, sweep=True)
            placement, parallel, direct = (
                settings[k] for k in ("gdp_placement", "parallel_summary_paths", "gdp_direct_prep")
            )
            if (
                row.get("summary_workers") != (96 if parallel else 48)
                or row["fabric_payload_bytes"] != FlashConfig.FABRIC_PAYLOAD_SIZE
            ):
                raise ValueError(f"Wrong GDP scan at {key}")
            heads, mask = _GDP_LAYOUTS[placement]
            if row.get("heads_per_relay_core", 2) != heads or row.get("correction_cores_per_head") != 6:
                raise ValueError(f"Mismatch in GDP relay geometry at {key}")
            spill = 0 if placement == "resident" else int(KDA_SPILL_MIB * MIB)
            if (
                row["prepare_l1_mask"] != mask
                or row.get("prepare_dram_bytes") != spill
                or row.get("prepare_in_dram") is not bool(spill)
            ):
                raise ValueError(f"Mismatched prepare_l1_mask or spilled bytes at {key}")
            if row["terms_in_dram"] is not False:
                raise ValueError(f"Mismatched terms_in_dram at {key}")
            for name in ("output_sha256", "gdp_state_sha256"):
                if not re.fullmatch("[0-9a-f]{64}", row.get(name, "")):
                    raise ValueError(f"Missing {name} at {key}")
            times = _profile_time(row, key)
            if not {"projection", "prepare", "scan", "relay"} <= row["programs_us"].keys():
                raise ValueError(f"Incomplete GDP profile at {key}")
            if ("pack" in row["programs_us"]) == direct:
                raise ValueError(f"Wrong GDP pack count at {key}")
            times["pack_us"] = row["programs_us"].get("pack", 0)
            times["pack_prepare_us"] = times["pack_us"] + row["programs_us"]["prepare"]
            # The preparation writes the spilled decay and the scan reads it once.
            times["decay_dram_bytes"] = 2 * spill
            # The projected interval includes the initial pad. The relay
            # interval includes the final slice and state publication.
            for name in ("projection", "prepare", "scan", "relay"):
                times[name + "_us"] = row["programs_us"][name]
            cases[key] = row, times
        return settings, cases

    base, baseline = collect(control)
    variant, trial = collect(candidate)
    changes = [(k, base[k], variant[k]) for k in base if base[k] != variant[k]]
    if len(changes) != 1 or changes[0] not in _GDP_CHANGES:
        raise ValueError("Expected one GDP change from a control to a supported candidate")
    change, left, right = _GDP_CHANGES[changes[0]]

    pairs = []
    for (layer, start), (old, before) in sorted(baseline.items()):
        new, after = trial[layer, start]
        for name in ("output_sha256", "gdp_state_sha256", "projection_plans"):
            if name not in old or new.get(name) != old[name]:
                raise ValueError(f"Mismatched {name} at layer {layer}, start {start}")
        pairs.append(
            {
                "layer": layer,
                "start": start,
                left: before,
                right: after,
                "first_chunk_passed": (_parity(new) and _parity(old)) if start == 0 else None,
                **{
                    f"{name}_saved_us": before[name + "_us"] - after[name + "_us"]
                    for name in ("trace", "projection", "pack", "prepare", "pack_prepare", "scan", "relay")
                },
            }
        )
    by_stage = []
    for rank in (0, 1):
        for start in TRACE_US["gdp"]:
            group = [x for x in pairs if x["layer"] // 26 == rank and x["start"] == start]
            by_stage.append(
                {
                    "rank": rank,
                    "start": start,
                    "calls": len(group),
                    "relay_model_per_call": {
                        side: relay_traffic(start, policy["relay_state_width"])
                        for side, policy in ((left, base), (right, variant))
                    },
                    "scan_state_per_call": {
                        side: summary_storage(
                            start, parallel=policy["parallel_summary_paths"], shared=policy["share_summary_state"]
                        )
                        for side, policy in ((left, base), (right, variant))
                    },
                    **{side + "_ms": sum(x[side]["trace_us"] for x in group) / 1000 for side in (left, right)},
                    **{
                        k: median(x[k] for x in group)
                        for k in (
                            "projection_saved_us",
                            "pack_saved_us",
                            "prepare_saved_us",
                            "pack_prepare_saved_us",
                            "scan_saved_us",
                            "relay_saved_us",
                        )
                    },
                    "pack_prepare_saved_ms": sum(x["pack_prepare_saved_us"] for x in group) / 1000,
                    "projection_saved_ms": sum(x["projection_saved_us"] for x in group) / 1000,
                    "relay_saved_ms": sum(x["relay_saved_us"] for x in group) / 1000,
                    "scan_saved_ms": sum(x["scan_saved_us"] for x in group) / 1000,
                    "trace_saved_ms": sum(x["trace_saved_us"] for x in group) / 1000,
                    "trace_passes": sum(x[right]["trace_us"] <= x[right]["limit_us"] for x in group),
                }
            )
    return dict(
        replay_comparison=_compare_traces(cfg, ((baseline[k][0], trial[k][0]) for k in sorted(baseline))),
        change=change,
        control_layout=base["gdp_placement"],
        candidate_layout=variant["gdp_placement"],
        control_parallel=base["parallel_summary_paths"],
        candidate_parallel=variant["parallel_summary_paths"],
        control_direct_prep=base["gdp_direct_prep"],
        candidate_direct_prep=variant["gdp_direct_prep"],
        control_state_width=base["relay_state_width"],
        candidate_state_width=variant["relay_state_width"],
        control_share_summary_state=base["share_summary_state"],
        candidate_share_summary_state=variant["share_summary_state"],
        first_chunk_passes=sum(row["first_chunk_passed"] is True for row in pairs),
        by_stage=by_stage,
        matched=pairs,
    )


def _dsa_profiles(cfg, stages, records, *, shortened):
    """Require 12 layers × four starts with clocks from the same packet policy."""
    cases = {}
    for key, row in _attention_rows(cfg, stages, records, "dsa"):
        _, start = key
        payload = FlashConfig.FABRIC_PAYLOAD_SIZE
        if row["fabric_payload_bytes"] != payload or row.get("vk_packets") is not shortened:
            raise ValueError(f"Wrong DSA packet control at {key}")
        dispatch = start + CHUNK >= FlashConfig.TWO_LEVEL_FROM
        if row["kv_transfer"] != ("dispatch" if dispatch else "overlap"):
            raise ValueError(f"Wrong DSA transport at {key}")
        selection = row["selection_us"]
        transfer = row["kv_rows"].get("dispatch")
        if dispatch:
            if (
                not transfer
                or "dispatch" not in selection
                or transfer["page_stride"] != ROW_BYTES
                or transfer["row_bytes"] != (VK_ROW_BYTES if shortened else ROW_BYTES)
                or transfer["rows_per_packet"] != (12 if shortened else 10)
                or transfer["payload_bytes"] != payload
            ):
                raise ValueError(f"Wrong DSA dispatch geometry at {key}")
        elif transfer is not None or "select_gather" not in selection or "dispatch" in selection:
            raise ValueError(f"Unexpected dispatch for a gather at {key}")
        for name in ("topk_sha256", "output_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", row.get(name, "")):
                raise ValueError(f"Missing {name} at {key}")
        if not all(math.isfinite(t) and t > 0 for t in selection.values()) or not math.isclose(
            sum(selection.values()), row["programs_us"]["selection"]
        ):
            raise ValueError(f"Invalid DSA device profile at {key}")
        cases[key] = row, dict(**_profile_time(row, key), dispatch_us=selection.get("dispatch"))
    return cases


def _qkv_pair(row, key):
    """Compare one gathered DSA against its independently refilled row-scatter control."""
    old = row.get("scatter_control")
    if not old or old.get("gather_qkv") is not False or row.get("gather_qkv") is not True:
        raise ValueError(f"Missing DSA scatter control at {key}")
    for name in (
        "block",
        "layer",
        "start",
        "tokens",
        "source",
        "topk_sha256",
        "fabric_payload_bytes",
        "kv_transfer",
        "kv_rows",
        "vk_packets",
        "scratch_rows",
    ):
        if name not in row or row[name] != old.get(name):
            raise ValueError(f"Mismatched QKV {name} at {key}")
    if not re.fullmatch("[0-9a-f]{64}", row["topk_sha256"]):
        raise ValueError(f"Missing QKV top-k IDs at {key}")
    if not _parity(row, "scatter_") or (row["start"] == 0 and not (_parity(row) and _parity(old))):
        raise ValueError(f"Failed QKV parity at {key}")

    # All the other MRS plans must remain identical. Require the original
    # 640 x 1,408 x 8,704 split and both replacement exchanges.
    def main(p):
        return (p["m"], p["k"], p["n"]) == (640, 1408, 8704)

    mrs = [p for p in old["projection_plans"] if main(p)]
    other = [p for p in old["projection_plans"] if not main(p)]
    if (
        len(mrs) != 1
        or mrs[0]["fidelity"] != "HiFi4"
        or mrs[0]["scatter_dim"] != -2
        or other != row["projection_plans"]
    ):
        raise ValueError(f"Mismatched QKV projection plans at {key}")

    def timing(r):
        t = _profile_time(r, key)
        parts = r["main_kv_us"]
        expected = {"qkv", "kv_gather", "kv_write"}
        if r["gather_qkv"]:
            expected.update(("query_exchange", "kv_exchange"))
        if (
            parts.keys() != expected
            or parts["kv_gather"] != 0
            or not all(math.isfinite(v) and v > 0 for k, v in parts.items() if k != "kv_gather")
            or not math.isclose(sum(parts.values()), r["programs_us"]["projection"])
        ):
            raise ValueError(f"Invalid QKV projection profile at {key}")
        return dict(**t, main_kv_us=parts, projection_us=sum(parts.values()))

    base, new = timing(old), timing(row)
    return dict(
        layer=row["layer"],
        start=row["start"],
        scatter=base,
        gathered=new,
        pcc=row["scatter_pcc"],
        nrmse=row["scatter_nrmse"],
        trace_saved_us=base["trace_us"] - new["trace_us"],
        projection_saved_us=base["projection_us"] - new["projection_us"],
    )


def qkv_sweep(cfg, stages, *, records):
    """Keep the full-layer trace and the sum of projection programs separate."""
    rows = _dsa_profiles(cfg, stages, records, shortened=True)
    pairs = [_qkv_pair(rows[key][0], key) for key in sorted(rows)]
    prefixes = []
    for start in TRACE_US["dsa"]:
        group = [p for p in pairs if p["start"] == start]
        prefixes.append(
            dict(
                start=start,
                pairs=len(group),
                worst_nrmse=max(p["nrmse"] for p in group),
                min_pcc=min(p["pcc"] for p in group),
                trace_passes=sum(p["gathered"]["trace_us"] <= p["gathered"]["limit_us"] for p in group),
                faster_traces=sum(p["trace_saved_us"] > 0 for p in group),
                median_projection_saved_us=median(p["projection_saved_us"] for p in group),
                median_trace_saved_us=median(p["trace_saved_us"] for p in group),
            )
        )
    return dict(
        replay_comparison=_compare_traces(cfg, ((row["scatter_control"], row) for row, _ in rows.values())),
        prefixes=prefixes,
        pairs=pairs,
    )


def dispatch_sweep(cfg, short, full, *, records):
    """Measure the packet change on identical eager selections, with gather as the negative control."""
    compact = _dsa_profiles(cfg, short, records, shortened=True)
    control = _dsa_profiles(cfg, full, records, shortened=False)
    results = []
    for layer, start in sorted(compact):
        row, new = compact[layer, start]
        baseline, old = control[layer, start]
        if row.get("gather_qkv", False) != baseline.get("gather_qkv", False):
            raise ValueError(f"Mismatched DSA QKV projection at layer {layer}, prior KV {start}")
        for name in ("topk_sha256", "output_sha256", "scratch_rows", "projection_plans"):
            if row[name] != baseline[name]:
                raise ValueError(f"Mismatched {name} at layer {layer}, prior KV {start}")
        results.append(
            dict(
                layer=layer,
                start=start,
                transfer=row["kv_transfer"],
                full=old,
                short=new,
                trace_saved_us=old["trace_us"] - new["trace_us"],
                dispatch_saved_us=None if new["dispatch_us"] is None else old["dispatch_us"] - new["dispatch_us"],
                first_chunk_passed=(_parity(row) and _parity(baseline)) if start == 0 else None,
            )
        )
    prefixes = []
    for start in TRACE_US["dsa"]:
        rows = [case for case in results if case["start"] == start]
        dispatch = [x["dispatch_saved_us"] for x in rows if x["dispatch_saved_us"] is not None]
        prefixes.append(
            dict(
                start=start,
                pairs=len(rows),
                trace_passes=sum(x["short"]["trace_us"] <= x["short"]["limit_us"] for x in rows),
                faster_traces=sum(x["trace_saved_us"] > 0 for x in rows),
                median_trace_saved_us=median(x["trace_saved_us"] for x in rows),
                median_dispatch_saved_us=median(dispatch) if dispatch else None,
            )
        )
    return dict(
        replay_comparison=_compare_traces(
            cfg, ((control[k][0], compact[k][0]) for k in sorted(compact)), dispatch_only=True
        ),
        fabric_payload_bytes=FlashConfig.FABRIC_PAYLOAD_SIZE,
        first_chunk_passes=sum(row["first_chunk_passed"] is True for row in results),
        prefixes=prefixes,
        pairs=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--qkv", action="store_true", help="Compare the DSA projection and its embedded scatter control"
    )
    parser.add_argument("--moe-start", type=int, help="Report 36 isolated MoE calls at this prompt offset")
    parser.add_argument("--moe-chunks", type=int, default=1, help="Number of consecutive chunks from --moe-start")
    parser.add_argument("--replay", type=Path, help="Match each activation to its recorded CPU layer input")
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--compare-serving", action="store_true", help="Compare projected and plain serving MoEs")
    compare.add_argument("--compare-serving-placement", action="store_true", help="Compare projected expert placements")
    compare.add_argument("--compare-conversion", action="store_true", help="Match a converted MoE to plain BFP4_B")
    parser.add_argument("--moe-tail-replay", type=Path, help="Include the final chunk of a second original replay")
    for side in ("top", "bottom"):
        parser.add_argument("--" + side, type=Path, nargs="+", required=True)
        parser.add_argument("--full-" + side, type=Path, nargs="+", help="DSA control log with 704-byte rows")
        parser.add_argument(
            "--gdp-control-" + side,
            "--serial-" + side,
            type=Path,
            dest="gdp_control_" + side,
            nargs="+",
            help="GDP control log for a preparation, worker or placement comparison",
        )
        parser.add_argument(
            "--separate-" + side,
            "--moe-control-" + side,
            type=Path,
            nargs="+",
            help="Matching MoE control log with a separate TP gather or the original expert schedule",
        )
    args = parser.parse_args()
    records = None if args.replay is None else json.loads((args.replay / "manifest.json").read_text())["records"]
    inputs = load_config(args.checkpoint), logged_cases(args.top), logged_cases(args.bottom)
    comparing = args.compare_conversion or args.compare_serving or args.compare_serving_placement
    if args.moe_tail_replay and not comparing:
        parser.error(
            "Use --moe-tail-replay with --compare-conversion, --compare-serving or --compare-serving-placement"
        )
    if comparing:
        if (
            not (args.separate_top and args.separate_bottom and args.replay)
            or args.moe_start is None
            or args.qkv
            or args.gdp_control_top
            or args.gdp_control_bottom
            or args.full_top
            or args.full_bottom
        ):
            parser.error("Compare conversions with --moe-control-top, --moe-control-bottom, --moe-start and --replay")
        records, extra = _conversion_inputs(args.replay, args.moe_tail_replay, args.moe_start, args.moe_chunks)
        compare_logs = compare_conversion if args.compare_conversion else compare_serving
        data = compare_logs(
            inputs[0],
            inputs[1:],
            (logged_cases(args.separate_top), logged_cases(args.separate_bottom)),
            start=args.moe_start,
            chunks=args.moe_chunks,
            records=records,
            extra_starts=extra,
            **({"placement": True} if args.compare_serving_placement else {}),
        )
    elif args.qkv:
        if (
            args.gdp_control_top
            or args.gdp_control_bottom
            or args.full_top
            or args.full_bottom
            or args.separate_top
            or args.separate_bottom
            or args.moe_start is not None
            or args.moe_chunks != 1
            or records is None
        ):
            parser.error("Use --qkv with --top, --bottom and --replay for DSA only")
        data = qkv_sweep(inputs[0], inputs[1:], records=records)
    elif args.gdp_control_top or args.gdp_control_bottom:
        if (
            not (args.gdp_control_top and args.gdp_control_bottom)
            or args.full_top
            or args.full_bottom
            or args.separate_top
            or args.separate_bottom
            or records is None
            or args.moe_start is not None
            or args.moe_chunks != 1
        ):
            parser.error("Use --gdp-control-top, --gdp-control-bottom and --replay together for GDP only")
        data = scan_sweep(
            inputs[0],
            inputs[1:],
            (logged_cases(args.gdp_control_top), logged_cases(args.gdp_control_bottom)),
            records=records,
        )
    elif args.separate_top or args.separate_bottom:
        if (
            args.full_top
            or args.full_bottom
            or not (args.separate_top and args.separate_bottom)
            or args.moe_start is None
            or records is None
        ):
            parser.error("Use --moe-control-top, --moe-control-bottom, --moe-start and --replay together for MoE only")
        data = compare_moe(
            inputs[0],
            inputs[1:],
            (logged_cases(args.separate_top), logged_cases(args.separate_bottom)),
            start=args.moe_start,
            chunks=args.moe_chunks,
            records=records,
        )
    elif args.full_top or args.full_bottom:
        if (
            not args.full_top
            or not args.full_bottom
            or records is None
            or args.moe_start is not None
            or args.moe_chunks != 1
        ):
            parser.error("Use --full-top, --full-bottom and --replay together for DSA only")
        data = dispatch_sweep(
            inputs[0], inputs[1:], (logged_cases(args.full_top), logged_cases(args.full_bottom)), records=records
        )
    elif args.moe_chunks == 1:
        data = report(*inputs, moe_start=args.moe_start, records=records)
    else:
        if args.moe_start is None or records is None:
            parser.error("Supply --moe-start and --replay for consecutive MoE calls")
        data = moe_sweep(*inputs, start=args.moe_start, chunks=args.moe_chunks, records=records)
    print(json.dumps(data, allow_nan=False, indent=2))
