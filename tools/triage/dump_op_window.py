#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    dump_op_window [--op-window=<n>]

Options:
    --op-window=<n>   Render ops with id in [min_running_op_id - n, max_running_op_id + n].
                      Use this to see what ran just before / what should have run next around
                      the currently-running set. [default: 10]

Description:
    Companion to `dump_running_operations`. Reads the same aggregation, then emits a
    context-window table of the ops with id in the window. One row per op:
      - Op Id (raw runtime id)
      - Status (`RUNNING` if currently observed in dispatcher mailboxes)
      - Op Name ("<removed>": the runtime no longer records op names)
      - Devices (sorted device labels currently running this op id)

    The window used to list the neighbouring (finished / not yet started) ops too, from
    Inspector's mesh workload runtime entries. Those were removed from the runtime, so only
    ops observed on a core are listed now.

Owner:
    onenezicTT
"""

from __future__ import annotations

from dataclasses import dataclass

from operation_provider import (
    run as get_operation_provider,
    RunningOperationAggregation,
)
from triage import (
    ScriptConfig,
    ScriptPriority,
    collection_serializer,
    log_warning,
    run_script,
    triage_field,
)
from ttexalens.context import Context


script_config = ScriptConfig(
    depends=["operation_provider"],
    priority=ScriptPriority.HIGH,
)


@dataclass
class OpWindowRow:
    op_id: int = triage_field("Op Id")
    status: str = triage_field("Status")
    op_name: str = triage_field("Op Name")
    devices: list[str] = triage_field("Devices", collection_serializer(", "))


def _build_raw_id_to_devices(aggregations: dict[int, RunningOperationAggregation]) -> dict[int, set[str]]:
    raw_to_devices: dict[int, set[str]] = {}
    for host_assigned_id, agg in aggregations.items():
        raw_to_devices.setdefault(host_assigned_id, set()).update(agg.device_labels)
    return raw_to_devices


def _device_sort_key(device_label: str):
    """Sort numerically when possible, lexicographically otherwise."""
    try:
        return (0, int(device_label, 0))
    except (TypeError, ValueError):
        return (1, device_label)


def run(args, context: Context):
    try:
        window: int = int(args["--op-window"])
    except (TypeError, ValueError):
        window = 0

    if window <= 0:
        log_warning(f"Op-id window suppressed: --op-window={window} (must be > 0).")
        return None

    bundle = get_operation_provider(args, context)
    aggregations = bundle.aggregations

    if not aggregations:
        return None

    raw_to_devices = _build_raw_id_to_devices(aggregations)

    # Only running ops are known (see Description), so every one of them is in the window.
    rows: list[OpWindowRow] = []
    for raw_id in sorted(raw_to_devices):
        rows.append(
            OpWindowRow(
                op_id=raw_id,
                status="RUNNING",
                op_name=aggregations[raw_id].operation_name or "N/A",
                devices=sorted(raw_to_devices[raw_id], key=_device_sort_key),
            )
        )
    return rows


if __name__ == "__main__":
    run_script()
