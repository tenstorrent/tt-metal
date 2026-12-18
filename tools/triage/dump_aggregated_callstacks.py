#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    dump_aggregated_callstacks [--device-visualization]

Options:
    --device-visualization           Show device visualizations instead of plain coordinate lists in the Locations column.

Description:
    Aggregates callstacks by (source-level frame signature, RISC and Operation Id) and shows:
      - Kernel Name
      - Op Id (host_assigned_id, for correlation with dump_running_operations.py)
      - Callstack
      - # of Cores
      - RISC Name
      - Locations or device visualizations (if --device-visualization)
    This significantly reduces the number of rows vs raw dump_callstacks.

    Only RISCs stopped inside their kernel are shown. Cores with Go Message = DONE and RISCs not
    enabled by the running program are always filtered out, use dump_callstacks to see every core.

    By default, the locations are trimmed to 10 entries. Use -v or -vv to show all locations.

    When --device-visualization is specified, the last column ("Locations")
    will show per-device ASCII visualizations (device grid)
    highlighting only the cores that belong to this aggregated row.

    Note: This script is disabled by default. To enable it, set the environment variable:
        TT_TRIAGE_ENABLE_AGGREGATED_CALLSTACKS=1

Owner:
    onenezicTT
"""

import os
from collections import defaultdict
from dataclasses import dataclass

from triage import ScriptConfig, log_check_risc, run_script, triage_field
from callstack_provider import (
    KernelCallstackWithMessage,
    format_callstack_with_message,
    CallstackProvider,
    CallstacksData,
    run as get_callstack_provider,
)
from run_checks import run as get_run_checks, device_description_serializer
from ttexalens.hardware.risc_debug import RiscDebug
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.elf import CallstackEntry
from ttexalens.context import Context
from ttexalens.device import Device
from ttexalens.memory_access import NO_MEMORY_ACCESS
from ttexalens.umd_device import TimeoutDeviceRegisterError

script_config = ScriptConfig(
    depends=["run_checks", "callstack_provider"],
    disabled=os.environ.get("TT_TRIAGE_ENABLE_AGGREGATED_CALLSTACKS") != "1",
)

BLOCK_TYPES_TO_CHECK = ["tensix", "idle_eth", "active_eth", "dram"]
DEFAULT_MAX_LOCATIONS = 10


def _frame_signature(
    callstack: list[CallstackEntry], message: str | None
) -> tuple[str | None | tuple[str | None, str | None, int | None], ...]:
    return (message,) + tuple(
        (
            frame.function_name,
            frame.file_info.file if frame.file_info is not None else None,
            frame.file_info.line if frame.file_info is not None else None,
        )
        for frame in callstack
    )


def _render_device_for_bucket(
    device: Device,
    hits_for_device: set[tuple[int, int]],
) -> str:
    """Render a compact device grid showing which cores are active."""

    header = f"Device {device.id}:"

    functional_workers = set()
    max_x, max_y = 0, 0
    locs_to_check = device.get_block_locations("functional_workers")
    locs_to_check.extend(device.get_block_locations("eth"))
    for block_loc in locs_to_check:
        x, y = block_loc._noc0_coord
        functional_workers.add((x, y))
        max_x = max(max_x, x)
        max_y = max(max_y, y)

    lines = [header]

    col_header = "  " + "".join(f"{x:2}" for x in range(0, max_x + 1))
    lines.append(col_header)

    # Grid rows starting from y=0
    for y in range(0, max_y + 1):
        row = f"{y:2}"  # Row label (2 chars)
        for x in range(0, max_x + 1):
            if (x, y) in hits_for_device:
                row += " R"  # Active core (2 chars: space + R)
            elif (x, y) in functional_workers:
                row += " ."  # Inactive functional worker (2 chars: space + dot)
            else:
                row += "  "  # Not a functional worker (2 spaces)
        lines.append(row)

    return "\n".join(lines)


@dataclass
class AggregatedCallstackRow:
    kernel_name: str | None = triage_field("Kernel Name")
    op_id: int | str | None = triage_field("Op Id")  # host_assigned_id from dispatcher, or "N/A (read error)"
    callstack: KernelCallstackWithMessage = triage_field("Kernel Callstack", format_callstack_with_message)
    core_count: int = triage_field("# of Cores")
    risc_name: str = triage_field("RISC Name")
    devices: str = triage_field("Devices")
    locations: str = triage_field("Locations")


class AggregationBucket:
    """Helper class that accumulates per-group data for aggregation."""

    def __init__(self, first: CallstacksData, risc_name: str):
        d = first.dispatcher_core_data
        self.kernel_name = d.kernel_name
        self.op_id = d.host_assigned_id
        cs = first.kernel_callstack_with_message
        if not cs.callstack and first.pc is not None:
            # No frames to show the PC, so prefix it to the failure message
            cs = KernelCallstackWithMessage(callstack=[], message=f"0x{first.pc:08X} {cs.message}", pc=first.pc)
        self.callstack = cs
        self.risc_name = risc_name

        # Existing aggregation for plain text mode
        self.core_locations: set[str] = set()
        self.device_labels: set[str] = set()

        # Helper for device visualization mode
        self.per_core_hits: dict[int, set[tuple[int, int]]] = defaultdict(set)

    def add_core(self, location: OnChipCoordinate, device_label: str):
        """Add a core to this aggregation bucket."""

        coord_str = location.to_user_str()
        self.core_locations.add(f"{device_label}:{coord_str}")
        self.device_labels.add(device_label)

        dev_id = location.device.id
        x, y = location._noc0_coord
        self.per_core_hits[dev_id].add((x, y))

    def to_row(self, visualize_devices: bool, verbose: bool, context: Context) -> AggregatedCallstackRow:
        """Convert the bucket to an immutable row for display."""

        if visualize_devices:
            # Build one big visualization string for all devices in this bucket
            device_blocks: list[str] = []

            for dev_id in sorted(self.per_core_hits.keys()):
                device: Device = context.find_device_by_id(dev_id)
                hits_for_device = self.per_core_hits[dev_id]
                vis = _render_device_for_bucket(device, hits_for_device)
                device_blocks.append(vis + "\n")

            locations_str = "\n\n".join(device_blocks) if device_blocks else ""
        else:
            locations = self.core_locations
            if not verbose and len(locations) > DEFAULT_MAX_LOCATIONS:
                locations_str = ", ".join(list(locations)[:DEFAULT_MAX_LOCATIONS]) + ", ..."
            else:
                locations_str = ", ".join(list(locations))

        devices_str = ", ".join(sorted(self.device_labels)) if self.device_labels else ""

        return AggregatedCallstackRow(
            kernel_name=self.kernel_name,
            op_id=self.op_id,
            callstack=self.callstack,
            core_count=len(self.core_locations),
            risc_name=self.risc_name,
            devices=devices_str,
            locations=locations_str,
        )


def _collect_aggregated(
    callstack_provider: CallstackProvider,
    run_checks,
    visualize_devices: bool,
    verbose: bool,
    context: Context,
) -> list[AggregatedCallstackRow] | None:
    """Collect callstacks and aggregate cores stopped in a kernel by (frames, risc, op_id)."""

    def per_core(risc_debug: RiscDebug) -> CallstacksData | None:
        risc_name = risc_debug.risc_location.risc_name
        location = risc_debug.risc_location.location
        try:
            if not callstack_provider.dispatcher_data.risc_enabled(risc_name):
                return None
            # Filter DONE / not-enabled-by-design cores
            if callstack_provider.dispatcher_data.is_idle_in_default_view(risc_debug.risc_location):
                return None

            return callstack_provider.get_cached_callstacks(risc_debug)
        except TimeoutDeviceRegisterError:
            raise
        except Exception as e:
            log_check_risc(
                risc_name,
                location,
                False,
                f"[warning]Failed to dump callstacks: {e}[/]",
                risc_debug.risc_location.neo_id,
            )
            return None

    results = run_checks.run_per_core_check(
        per_core,
        block_filter=BLOCK_TYPES_TO_CHECK,
    )

    if not results:
        return None

    # Aggregate by (source-level frames, risc, op_id)
    buckets: dict[tuple, AggregationBucket] = {}

    for check_result in results:
        if check_result.result is None:
            continue

        cs_data: CallstacksData = check_result.result
        d = cs_data.dispatcher_core_data
        pc = cs_data.pc

        if pc is None or d.kernel_path is None or d.kernel_offset is None:
            continue

        # Skip cores not in kernel
        cs = cs_data.kernel_callstack_with_message
        kernel_elf = callstack_provider.elfs_cache[d.kernel_path].with_load_address(d.kernel_offset)
        if cs.callstack and kernel_elf.get_frame_description(pc, NO_MEMORY_ACCESS) is None:
            continue

        key = (
            _frame_signature(cs.callstack, cs.message),
            check_result.risc_name,
            d.host_assigned_id,
        )
        bucket = buckets.get(key)
        if bucket is None:
            bucket = AggregationBucket(cs_data, check_result.risc_name)
            buckets[key] = bucket

        # Get device label from device description
        device_label = device_description_serializer(check_result.device_description)
        bucket.add_core(location=check_result.location, device_label=device_label)

    # Sort ascending by op_id
    sorted_buckets = sorted(buckets.values(), key=lambda b: (b.op_id is None, b.op_id))
    return [b.to_row(visualize_devices, verbose, context) for b in sorted_buckets]


def run(args, context: Context):
    """Main entry point for the script."""
    visualize_devices: bool = args["--device-visualization"]
    verbose: bool = args["-v"] >= 1

    run_checks = get_run_checks(args, context)
    callstack_provider = get_callstack_provider(args, context)

    return _collect_aggregated(
        callstack_provider=callstack_provider,
        run_checks=run_checks,
        visualize_devices=visualize_devices,
        verbose=verbose,
        context=context,
    )


if __name__ == "__main__":
    run_script()
