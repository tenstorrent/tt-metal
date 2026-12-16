#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    operation_provider [--include-done]

Options:
    --include-done   Show all cores including ones with Go Message = DONE.
                     By default, DONE cores are filtered out.

Description:
    Data provider for the running-ops view chain. Builds a per-`host_assigned_id`
    aggregation: scans every dispatcher core, filters DONE/idle cores (unless
    --include-done), and accumulates per-op device/core/kernel sets. The mailbox
    holds the raw runtime_id for both fast and slow dispatch.

    Operation name, parameters and trace id used to come from Inspector's mesh
    workload runtime entries. The runtime no longer records them, so they are
    reported as "<removed>".

    Cached with @triage_singleton so dump_running_operations, dump_op_window,
    and dump_op_mesh share a single iteration over the dispatcher cores.

Owner:
    onenezicTT
"""

from __future__ import annotations

from dataclasses import dataclass

from dispatcher_data import run as get_dispatcher_data, DispatcherData, DispatcherCoreData
from run_checks import (
    run as get_run_checks,
    RunChecks,
    device_description_serializer,
)
from triage import (
    ScriptConfig,
    ScriptPriority,
    log_check,
    log_check_risc,
    triage_singleton,
    run_script,
)
from ttexalens.context import Context
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.hardware.risc_debug import RiscLocation
from ttexalens.umd_device import TimeoutDeviceRegisterError
from utils import REMOVED_FIELD


script_config = ScriptConfig(
    data_provider=True,
    depends=["run_checks", "dispatcher_data"],
    priority=ScriptPriority.HIGH,
)


# Core filtering - matches the historical block list from dump_running_operations.
BLOCK_TYPES_TO_CHECK = ["tensix", "idle_eth", "active_eth", "dram"]

@dataclass
class OperationInfo:
    name: str
    parameters: str

    @staticmethod
    def empty() -> "OperationInfo":
        return OperationInfo(name="", parameters="")

    @staticmethod
    def removed() -> "OperationInfo":
        """Op info of a dispatched op: the runtime no longer records op names/parameters."""
        return OperationInfo(name=REMOVED_FIELD, parameters=REMOVED_FIELD)


def _format_core_location(device_label: str | None, location: OnChipCoordinate | None) -> str:
    """Format a core location as device:coordinate string."""
    if location is None:
        return "N/A"
    if device_label is None:
        return location.to_user_str()
    return f"{device_label}:{location.to_user_str()}"


@dataclass
class RunningKernel:
    name: str
    risc_location: RiscLocation  # one RISC running the kernel


class RunningOperationAggregation:
    """Mutable accumulator for all cores running operations under the same host assigned ID."""

    def __init__(
        self,
        host_assigned_id: int,
        operation_name: str = "",
        operation_parameters: str = "",
        previous_host_assigned_id: int | None = None,
        previous_operation_name: str = "",
        previous_operation_parameters: str = "",
    ):
        self.host_assigned_id = host_assigned_id
        self.operation_name = operation_name
        self.operation_parameters = operation_parameters
        self.previous_host_assigned_id = previous_host_assigned_id
        self.previous_operation_name = previous_operation_name
        self.previous_operation_parameters = previous_operation_parameters
        self.core_locations: set[str] = set()
        self.device_labels: set[str] = set()
        self.kernels: dict[int, RunningKernel] = {}

    def add_core(self, device_label: str, risc_location: RiscLocation, core: DispatcherCoreData) -> None:
        self.core_locations.add(_format_core_location(device_label, risc_location.location))
        self.device_labels.add(device_label)
        if core.kernel is not None:
            self.kernels[core.watcher_kernel_id] = RunningKernel(core.kernel.name, risc_location)


@dataclass
class RunningOpsAggregation:
    """Bundle of aggregations shared by all running-ops consumers."""

    aggregations: dict[int, "RunningOperationAggregation"]


def _collect_dispatcher_data(
    dispatcher_data: DispatcherData,
    risc_location: RiscLocation,
    show_all_cores: bool,
) -> DispatcherCoreData | None:
    location = risc_location.location
    risc_name = risc_location.risc_name
    if not dispatcher_data.risc_enabled(risc_name):
        return None

    try:
        dispatcher_core_data = dispatcher_data.get_cached_core_data(risc_location)
    except TimeoutDeviceRegisterError:
        raise
    except Exception as e:
        log_check_risc(
            risc_name,
            location,
            False,
            f"Failed to read dispatcher data for running operations aggregation: {e}",
        )
        return None

    if not show_all_cores and dispatcher_core_data.go_message == "DONE":
        return None

    if dispatcher_core_data.host_assigned_id in (None, 0):
        return None

    return dispatcher_core_data


@triage_singleton
def run(args, context: Context) -> RunningOpsAggregation:
    """Build the running-ops aggregation. Cached per (args, context)."""
    show_all_cores: bool = args["--include-done"]

    dispatcher_data = get_dispatcher_data(args, context)
    run_checks: RunChecks = get_run_checks(args, context)

    collected_results = run_checks.run_per_core_check(
        lambda risc_debug: _collect_dispatcher_data(dispatcher_data, risc_debug.risc_location, show_all_cores),
        block_filter=BLOCK_TYPES_TO_CHECK,
    )

    aggregations: dict[int, RunningOperationAggregation] = {}

    if not collected_results:
        return RunningOpsAggregation(aggregations)

    # Per-iteration error isolation: a single bad row should not drop the whole table.
    for check_result in collected_results:
        try:
            if check_result.result is None:
                continue
            if not isinstance(check_result.result, DispatcherCoreData):
                continue

            dispatcher_core_data: DispatcherCoreData = check_result.result
            host_assigned_id = dispatcher_core_data.host_assigned_id
            if host_assigned_id is None or host_assigned_id == 0:
                continue

            dispatch_mode = dispatcher_core_data.dispatch_mode

            op_info = OperationInfo.removed()

            # Slow dispatch (HOST) overwrites a single launch slot in the mailbox, so the
            # "previous" entry is stale/invalid there.
            if dispatch_mode == "HOST":
                prev_runtime_id = None
                prev_op_info = OperationInfo.empty()
            else:
                prev_runtime_id = dispatcher_core_data.previous_host_assigned_id
                if prev_runtime_id is not None and prev_runtime_id != 0:
                    prev_op_info = OperationInfo.removed()
                else:
                    prev_op_info = OperationInfo.empty()

            aggregation = aggregations.setdefault(
                host_assigned_id,
                RunningOperationAggregation(
                    host_assigned_id,
                    op_info.name,
                    op_info.parameters,
                    prev_runtime_id if prev_runtime_id and prev_runtime_id > 0 else None,
                    prev_op_info.name,
                    prev_op_info.parameters,
                ),
            )

            aggregation.add_core(
                device_description_serializer(check_result.device_description),
                RiscLocation(check_result.location, check_result.neo_id, check_result.risc_name),
                dispatcher_core_data,
            )
        except Exception as e:
            log_check(False, f"Failed to aggregate one core's running-op data: {e}")
            continue

    return RunningOpsAggregation(aggregations)


if __name__ == "__main__":
    run_script()
