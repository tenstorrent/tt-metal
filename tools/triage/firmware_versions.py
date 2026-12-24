#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    firmware_versions

Description:
    Reports per-device firmware component versions read from ARC telemetry:
    ETH, Device Manager (app and bootloader), Flash Bundle and CM.
    Requires ARC firmware >= 18.4.

Owner:
    macimovic
"""

from dataclasses import dataclass

from triage import ScriptConfig, triage_field, run_script
from ttexalens.context import Context
from ttexalens.device import Device
from triage_hw_utils import read_tag, device_has_firmware, decode_wormhole_eth_fw_version

from run_checks import run as get_run_checks

script_config = ScriptConfig(depends=["run_checks"])


@dataclass
class FirmwareVersionsRow:
    eth_fw: str = triage_field("ETH FW")
    dm_app_fw: str = triage_field("DM App FW")
    dm_bl_fw: str = triage_field("DM BL FW")
    flash_bundle: str = triage_field("Flash Bundle")
    cm_fw: str = triage_field("CM FW")


def get_firmware_versions(device: Device) -> FirmwareVersionsRow | None:
    if not device_has_firmware(device):
        return None
    device_id = device.id
    eth_decoder = decode_wormhole_eth_fw_version if device.is_wormhole() else None
    return FirmwareVersionsRow(
        eth_fw=read_tag(device_id, "ETH_FW_VERSION", eth_decoder),
        dm_app_fw=read_tag(device_id, "DM_APP_FW_VERSION"),
        dm_bl_fw=read_tag(device_id, "DM_BL_FW_VERSION"),
        flash_bundle=read_tag(device_id, "FLASH_BUNDLE_VERSION"),
        cm_fw=read_tag(device_id, "CM_FW_VERSION"),
    )


def run(args, context: Context):
    run_checks = get_run_checks(args, context)
    return run_checks.run_per_device_check(lambda device: get_firmware_versions(device))


if __name__ == "__main__":
    run_script()
