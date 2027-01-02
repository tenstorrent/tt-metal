#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    run_checks [--dev=<device_id>]... [--loc=<location>]...

Options:
    --dev=<device_id>   Specify the device id. Repeatable. 'all' is also an option  [default: in_use]
    --loc=<location>    Specify location/core. Repeatable. Logical coordinates only: R,C (tensix), eX,Y (eth), dX,Y / CHn (dram). Default: all locations

Description:
     Data provider script for running checks on devices, block locations and RISC cores. This script provides a single interface for:
    - Device selection and filtering
    - Block location extraction by block type and filtering
    - Running checks per device
    - Running checks per block location
    - Running checks per RISC core

    This enables other scripts to easily run comprehensive checks across all devices and their
    block locations and RISC cores without needing to depend on multiple separate scripts.

Owner:
    adjordjevic-TT
"""

import os
from collections import defaultdict
from collections.abc import Callable
from functools import cached_property
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypeVar, cast, get_args

from inspector_data import run as get_inspector_data, InspectorData
from triage import (
    triage_singleton,
    ScriptConfig,
    TTTriageError,
    triage_field,
    recurse_field,
    run_script,
    log_warning_device,
    log_warning_location,
    log_warning_risc,
    create_progress,
    log_check,
)
from triage_session import get_triage_session
from ttexalens.context import Context
from ttexalens.device import Device
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.umd_device import TimeoutDeviceRegisterError
from ttexalens.exceptions import RiscHaltError
from ttexalens.hardware.risc_debug import RiscDebug
import utils
from metal_device_id_mapping import run as get_metal_device_id_mapping, MetalDeviceIdMapping

script_config = ScriptConfig(
    data_provider=True,
)

# Block and core types that scripts return.
BlockType: TypeAlias = Literal["idle_eth", "active_eth", "tensix", "eth", "dram"]
CoreType: TypeAlias = Literal[
    "brisc",
    "trisc0",
    "trisc1",
    "trisc2",
    "trisc3",
    "ncrisc",
    "erisc",
    "erisc0",
    "erisc1",
    "drisc",
    "rocket0",
    "rocket1",
    "rocket2",
    "rocket3",
    "rocket4",
    "rocket5",
    "rocket6",
    "rocket7",
]

BLOCK_TYPES: list[BlockType] = list(get_args(BlockType))
CORE_TYPES: set[CoreType] = set(get_args(CoreType))

# We need to map triage block types to inspector block types since we cannot use _ in capnp struct names
INSPECTOR_BLOCK_TYPES = {
    "idle_eth": "idleEth",
    "active_eth": "activeEth",
}


# Classes for storing check results for devices, blocks and cores


@dataclass
class CheckResult:
    result: object = recurse_field()

    # Hack to make result the last field to preserve header order
    def __post_init__(self):
        self.__dataclass_fields__["result"] = self.__dataclass_fields__.pop("result")


@dataclass
class DeviceDescription:
    device: Device
    use_unique_id: bool


def device_description_serializer(device_desc: DeviceDescription) -> str:
    return hex(device_desc.device.unique_id) if device_desc.use_unique_id else str(device_desc.device.id)


CheckResultT = TypeVar("CheckResultT", bound=CheckResult)


@dataclass
class PerDeviceCheckResult(CheckResult):
    device_description: DeviceDescription = triage_field("Dev", device_description_serializer)


@dataclass
class PerBlockCheckResult(PerDeviceCheckResult):
    location: OnChipCoordinate = triage_field("Loc")


@dataclass
class PerCoreCheckResult(PerBlockCheckResult):
    risc_name: str = triage_field("RiscV")
    neo_id: int | None = triage_field("NEO")


def get_devices(
    devices: list[str],
    inspector_data: InspectorData | None,
    metal_device_id_mapping: MetalDeviceIdMapping | None,
    context: Context,
) -> list[Device]:
    if len(devices) == 1 and devices[0].lower() == "in_use":
        if inspector_data is None or metal_device_id_mapping is None:
            # No Inspector. Fall back to TT_METAL_VISIBLE_DEVICES - exalens sees the same subset.
            if os.environ.get("TT_METAL_VISIBLE_DEVICES"):
                utils.WARN(
                    f"  Inspector unavailable; using the {len(context.devices)} device(s) "
                    f"exposed via TT_METAL_VISIBLE_DEVICES."
                )
                return list(context.devices.values())
            raise TTTriageError(
                "Triage (with --dev=in_use) needs Inspector data or TT_METAL_VISIBLE_DEVICES set; "
                "pass --dev=<id> or --dev=all to override and use specific or all devices correspondingly."
            )
        metal_device_ids = list(inspector_data.getDevicesInUse().metalDeviceIds)

        if len(metal_device_ids) == 0:
            # Live "in use" list is empty - most often because firmware init failed and
            # devices were torn down. Fall back to the SystemMesh's configured local set.
            system_mesh = inspector_data.getSystemMesh().systemMesh
            metal_device_ids = [m.localChipId for m in system_mesh.mappedDevices if m.isLocal]
            if len(metal_device_ids) > 0:
                utils.WARN(
                    f"  No devices in use found in inspector data - firmware init likely failed. "
                    f"Falling back to the {len(metal_device_ids)} device(s) configured in the System Mesh."
                )
            else:
                raise TTTriageError(
                    "Cannot determine which devices to inspect: no active devices in metal and the "
                    "System Mesh has no host-local devices."
                )
        device_ids = [
            device_id
            for metal_device_id in metal_device_ids
            if (device_id := metal_device_id_mapping.get_device_id(metal_device_id)) is not None
        ]
    elif len(devices) == 1 and devices[0].lower() == "all":
        device_ids = [int(id) for id in context.devices.keys()]
    else:
        device_ids = [int(id) for id in devices]

    return [context.devices[id] for id in device_ids]


def _convert_to_on_chip_coordinates(
    device: Device, block_locations: list, block_type: BlockType
) -> list[OnChipCoordinate]:
    on_chip_coordinates: list[OnChipCoordinate] = []
    for location in block_locations:
        coord_str = f"e{location.x},{location.y}" if "eth" in block_type.lower() else f"{location.x},{location.y}"
        # We skip e0,15 on wormhole devices since it is reserved for syseng use
        if coord_str == "e0,15" and device.is_wormhole() and device.is_local:
            continue
        on_chip_coordinates.append(OnChipCoordinate.create(coord_str, device))
    return on_chip_coordinates


def _make_device_map(devices: list[Device]) -> dict[int, Device]:
    return {device.id: device for device in devices}


def _exalens_block_locations(device: Device, block_type: BlockType) -> list[OnChipCoordinate]:
    if block_type == "active_eth":
        return device.active_eth_block_locations
    if block_type == "idle_eth":
        return device.idle_eth_block_locations
    if block_type == "dram" and not device.is_blackhole():
        return []
    return device.get_block_locations("functional_workers" if block_type == "tensix" else block_type)


def get_block_locations(
    devices: list[Device],
    locations: list[str],
    inspector_data: InspectorData | None,
    metal_device_id_mapping: MetalDeviceIdMapping | None,
) -> dict[Device, dict[BlockType, list[OnChipCoordinate]]]:
    block_locations: dict[Device, dict[BlockType, list[OnChipCoordinate]]] = defaultdict(dict)
    covered: set[Device] = set()

    if inspector_data is not None and metal_device_id_mapping is not None:
        device_map = _make_device_map(devices)
        chip_blocks_list = inspector_data.getBlocksByType().chips
        for i in range(len(chip_blocks_list)):
            metal_device_id = chip_blocks_list[i].chipId
            device_id = metal_device_id_mapping.get_device_id(metal_device_id)
            if device_id in device_map:
                device = device_map[device_id]
                covered.add(device)
                for block_type in BLOCK_TYPES:
                    if block_type in INSPECTOR_BLOCK_TYPES:
                        block_locations[device][block_type] = _convert_to_on_chip_coordinates(
                            device, getattr(chip_blocks_list[i].blocks, INSPECTOR_BLOCK_TYPES[block_type]), block_type
                        )
                    else:
                        block_locations[device][block_type] = _exalens_block_locations(device, block_type)
                # Metal reports the DRAM cores it manages (TRANSLATED coords), excluding the
                # syseng-owned NOC0 worker endpoints (which serve CMFW DRAM telemetry and run no
                # DRISC firmware). Prefer that authoritative list over the exalens enumeration, which
                # would include the NOC0 endpoints and dump garbage from them. TRANSLATED coords avoid
                # the UMD-vs-metal logical-DRAM numbering mismatch.
                dram_cores = chip_blocks_list[i].dramCores
                if len(dram_cores) > 0:
                    block_locations[device]["dram"] = [
                        OnChipCoordinate(c.x, c.y, "translated", device, "dram") for c in dram_cores
                    ]

    # Exalens fallback for any device Inspector didn't cover (no inspector at all, or
    # Inspector's getBlocksByType is missing this device).
    for device in devices:
        if device in covered:
            continue
        for block_type in BLOCK_TYPES:
            block_locations[device][block_type] = _exalens_block_locations(device, block_type)

    # Keep only the requested locations. Only logical coordinates are accepted - physical (noc0)
    # layout shifts with harvesting, so a logical string maps to the same core on every device.
    if locations:
        for loc in locations:
            if "-" in loc:
                raise TTTriageError(f"--loc expects a logical coordinate (R,C / eX,Y / dX,Y / CHn), got '{loc}'")
        for device in devices:
            wanted = {OnChipCoordinate.create(loc, device) for loc in locations}
            for block_type in BLOCK_TYPES:
                block_locations[device][block_type] = [
                    location for location in block_locations[device][block_type] if location in wanted
                ]

    return block_locations


class RunChecks:
    def __init__(
        self,
        devices: list[Device],
        block_locations: dict[Device, dict[BlockType, list[OnChipCoordinate]]],
        metal_device_id_mapping: MetalDeviceIdMapping | None,
    ):
        self.devices = devices
        self.metal_device_id_mapping = metal_device_id_mapping
        self.block_locations: dict[Device, dict[BlockType, list[OnChipCoordinate]]] = block_locations
        # If any device has a metal<->exalens mismatch, show all devices as hex unique_id.
        if metal_device_id_mapping is not None:
            self._use_unique_id = metal_device_id_mapping.mismatch_exists()
        else:
            self._use_unique_id = bool(os.environ.get("TT_METAL_VISIBLE_DEVICES"))
        # Pre-compute unique_id to device mapping for fast lookup
        self._unique_id_to_device: dict[int, Device] = {device.unique_id: device for device in devices}
        self._session = get_triage_session()

    @cached_property
    def _location_to_block_type_map(self) -> dict[OnChipCoordinate, BlockType]:
        map: dict[OnChipCoordinate, BlockType] = {}
        for device in self.devices:
            for block_type in BLOCK_TYPES:
                for location in self.block_locations[device][block_type]:
                    if location not in map:
                        map[location] = block_type
        return map

    def get_device_by_unique_id(self, unique_id: int) -> Device | None:
        return self._unique_id_to_device.get(unique_id)

    def get_block_type(self, location: OnChipCoordinate):
        log_check(
            location in self._location_to_block_type_map,
            f"Location {location.to_user_str()} not found in location to block type map",
        )
        return self._location_to_block_type_map[location]

    def _collect_results(
        self, result: list[CheckResultT], check_result: object, result_type: type[CheckResultT], **kwargs
    ) -> list[CheckResultT]:
        """Helper to collect and wrap check results consistently."""
        if check_result is None:
            return result
        if isinstance(check_result, list):
            for item in check_result:
                if not isinstance(item, CheckResult):
                    result.append(result_type(result=item, **kwargs))
                else:
                    result.append(cast(CheckResultT, item))
        else:
            if not isinstance(check_result, CheckResult):
                result.append(result_type(result=check_result, **kwargs))
            else:
                result.append(cast(CheckResultT, check_result))
        return result

    def run_per_device_check(
        self,
        check: Callable[[Device], object],
        print_broken_devices: bool = True,
        include_broken_devices: bool = False,
    ) -> list[PerDeviceCheckResult] | None:
        """Run a check function on each device, collecting results.

        include_broken_devices: also run the check on devices an earlier check marked broken. Only for a
        check that does not access the device.
        """
        result: list[PerDeviceCheckResult] = []
        with create_progress() as progress:
            device_task = progress.add_task(
                "Processing devices", total=len(self.devices), visible=len(self.devices) > 1
            )
            try:
                for device in self.devices:
                    # Skipping broken devices
                    if not include_broken_devices and self._session.is_device_broken(device):
                        continue
                    try:
                        check_result = check(device)
                    except TimeoutDeviceRegisterError as e:
                        self._session.add_broken_device(device)
                        if print_broken_devices:
                            log_warning_device(
                                device, f"Triage broke device with: {e}. This device will be skipped from now on."
                            )
                        if device.is_local:
                            # We are classifying remote devices as broken since we cannot access them if their local device is broken
                            for remote_device in device.remote_devices:
                                # Broken remote devices will inherit the error from the local device
                                self._session.add_broken_device(remote_device)
                                if print_broken_devices:
                                    log_warning_device(
                                        remote_device,
                                        f"Will be skipped from now on due to its local device (device {device.id}) being broken.",
                                    )
                        continue
                    except Exception as e:
                        log_warning_device(device, f"Skipping: {str(e)}")
                        continue
                    # Use the common result collection helper
                    self._collect_results(
                        result,
                        check_result,
                        PerDeviceCheckResult,
                        device_description=DeviceDescription(device, self._use_unique_id),
                    )
                    progress.advance(device_task)
                return result if len(result) > 0 else None
            finally:
                progress.remove_task(device_task)

    def run_per_block_check(
        self, check: Callable[[OnChipCoordinate], object], block_filter: list[str] | str | None = None
    ) -> list[PerBlockCheckResult] | None:
        """Run a check function on each block location, collecting results."""
        # block_filter strings are expected to be valid BlockType values.
        block_types_to_check: list[BlockType] = (
            BLOCK_TYPES
            if block_filter is None
            else cast("list[BlockType]", [block_filter])
            if isinstance(block_filter, str)
            else cast("list[BlockType]", block_filter)
        )

        # Outside the per-device check, so a device that times out keeps its rows from before the timeout.
        result: list[PerBlockCheckResult] = []

        def per_device_blocks_check(device: Device) -> None:
            """Check all block locations for a single device."""
            with create_progress() as progress:
                progress_count = 0
                for block_type in block_types_to_check:
                    for location in self.block_locations[device][block_type]:
                        progress_count += 1
                device_task = progress.add_task(f"Processing NOC locations", total=progress_count)
                try:
                    for block_type in block_types_to_check:
                        for location in self.block_locations[device][block_type]:
                            try:
                                check_result = check(location)
                            except TimeoutDeviceRegisterError:
                                raise  # run_per_device_check marks the whole device broken
                            except Exception as e:
                                log_warning_location(location, f"Skipping: {e}")
                                check_result = None
                            progress.advance(device_task)
                            # Use the common result collection helper
                            self._collect_results(
                                result,
                                check_result,
                                PerBlockCheckResult,
                                device_description=DeviceDescription(device, self._use_unique_id),
                                location=location,
                            )
                finally:
                    progress.remove_task(device_task)

        self.run_per_device_check(per_device_blocks_check)
        return result if len(result) > 0 else None

    def run_per_core_check(
        self,
        check: Callable[[RiscDebug], object],
        block_filter: list[str] | str | None = None,
        core_filter: list[str] | str | None = None,
        print_broken_cores: bool = True,
    ) -> list[PerCoreCheckResult] | None:
        """Run a check function on each RISC core in each block location, collecting results."""

        # Filtering cores to check. core_filter strings are expected to be valid CoreType values.
        cores_to_check: set[CoreType] = (
            CORE_TYPES
            if core_filter is None
            else cast("set[CoreType]", {core_filter})
            if isinstance(core_filter, str)
            else cast("set[CoreType]", set(core_filter))
        )

        def per_block_cores_check(location: OnChipCoordinate) -> list[PerCoreCheckResult] | None:
            """Check all RISC cores for a single block location."""
            result: list[PerCoreCheckResult] = []

            # Get the block and its available RISC cores
            noc_block = location.device.get_block(location)

            for risc_debug in noc_block.all_riscs:
                risc_name = risc_debug.risc_location.risc_name
                neo_id = risc_debug.risc_location.neo_id
                # Skipping cores we do not want to check
                if risc_name not in cores_to_check:
                    continue
                try:
                    check_result = check(risc_debug)
                except RiscHaltError as e:
                    self._session.add_broken_core(risc_debug.risc_location)
                    if print_broken_cores:
                        log_warning_risc(risc_name, location, f"Broken: {e}.")
                    continue
                except Exception as e:
                    log_warning_risc(risc_name, location, f"Skipping: {str(e)}")
                    continue

                # Use the common result collection helper
                self._collect_results(
                    result,
                    check_result,
                    PerCoreCheckResult,
                    device_description=DeviceDescription(location.device, self._use_unique_id),
                    location=location,
                    risc_name=risc_name,
                    neo_id=neo_id,
                )

            return result if len(result) > 0 else None

        # Reuse the block iteration from run_per_block_check. The nested check wraps results as
        # PerCoreCheckResult, so the collected list contains PerCoreCheckResult items.
        return cast("list[PerCoreCheckResult] | None", self.run_per_block_check(per_block_cores_check, block_filter))


def _ungate_trisc_clocks(devices: list[Device], context: Context) -> None:
    """
    Turns the Tensix clock gaters off on the checked Blackhole devices, so the debug interface can reach TRISCs parked
    on their PC buffers: it can't reach a core whose clock is stopped (tt-isa-documentation Blackhole
    DebugInterface.md, "Clock gating"). Writes 0 without reading first; the gaters stay off until the chip is reset.
    Simulators are skipped: they don't gate clocks, and ttsim stops on a register write it doesn't model.
    """
    for device in devices:
        if not device.is_blackhole() or context.umd_api.get_device(device.id).is_simulation:
            continue
        for location in device.get_block_locations("functional_workers"):
            register_store = device.get_block(location).get_register_store()
            address = register_store.get_register_noc_address("RISCV_DEBUG_REG_CG_CTRL_EN")
            assert address is not None, "RISCV_DEBUG_REG_CG_CTRL_EN has no NOC address"
            location.noc_write32(address, 0)


@triage_singleton
def run(args, context: Context):
    devices_to_check = args["--dev"]
    locs_to_check = args["--loc"]
    try:
        inspector_data = get_inspector_data(args, context)
        metal_device_id_mapping = get_metal_device_id_mapping(args, context)
    except Exception:
        inspector_data = None
        metal_device_id_mapping = None
    devices = get_devices(devices_to_check, inspector_data, metal_device_id_mapping, context)
    _ungate_trisc_clocks(devices, context)
    block_locations = get_block_locations(devices, locs_to_check, inspector_data, metal_device_id_mapping)
    return RunChecks(devices, block_locations, metal_device_id_mapping)


if __name__ == "__main__":
    run_script()
