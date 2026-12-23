#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    check_l1_ecc

Description:
    L1 memory error counts of the Blackhole Tensix tiles, one row per tile that has any. L1 is stored
    as 16-byte words with an error correcting code: a single-bit error is corrected when the word is
    read, a double-bit error is only detected, so it is uncorrected.

    The counts come from the tile's ECC_STATUS debug register. What that register shows depends on the
    view selected in ECC_CTRL. Metal's firmware arms its L1 ECC halt at startup (the default on
    Blackhole, off with TT_METAL_DISABLE_L1_ECC_HALT) and leaves the view with the L1 counts selected:
    a double-bit count, a flag when that count wrapped, and a single-bit count. The firmware zeroes the
    counts when it arms the halt and again whenever its handler dismisses a false error from the L1
    rows that have no memory (3072 and up), so they cover the time since the last of those. This
    script never selects a view, because that is a write to a register the firmware's interrupt
    handler also writes. While a view without the counts is selected it reports no counts. The handler
    selects such a view for a moment whenever it dismisses a false error, and clears the counts as it
    leaves, so ECC_STATUS is read twice and the counts are used only if both reads agree.

    Inspector gives the address of the firmware's halt record, and 0 where Metal built the firmware
    without the halt: off Blackhole, or with the halt disabled, as it always is on a simulator. The
    script reports nothing for such a device and does not read its ECC registers. The view numbers,
    the fields of both registers and the layout of the halt record are read from the BRISC firmware
    ELF (hostdev/l1_ecc_halt_constants.h), so the script needs a workload that Inspector knows.

    An uncorrected error fails the check: wrong data was read from L1. Corrected errors are shown and
    are not a failure. Their count can include false errors from the rows without memory, so one count
    on one tile is weak evidence and the same tile counting again in the next run is strong evidence
    that its L1 is marginal.

    With the halt armed, an uncorrected error interrupts BRISC. Its handler writes a halt record to L1
    (a reason, the counts, and the bank and row of the error), stops the tile's NCRISC and stays in the
    handler until the next device open, which zeroes the record. The script recognises a halted tile
    as the host does, by the reason in that record, and reports it as a failure. The handler leaves a
    view without the counts selected, so the counts and the place of the error are taken from the
    record. A reason this script does not know is reported as a halt too. The L1 address in Halt
    assumes the default L1 bank interleave, as the host's own message does.

Owner:
    onenezicTT
"""

from dataclasses import dataclass

from ttexalens.context import Context
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.elf import ElfFile, ElfVariable
from ttexalens.memory_access import create_l1_memory_access

from dispatcher_data import run as get_dispatcher_data
from inspector_data import run as get_inspector_data
from metal_device_id_mapping import run as get_metal_device_id_mapping
from run_checks import run as get_run_checks
from triage import ScriptConfig, hex_serializer, log_check_location, run_script, triage_field

script_config = ScriptConfig(depends=["run_checks", "dispatcher_data", "inspector_data", "metal_device_id_mapping"])


class L1EccConstants:
    """Values from hostdev/l1_ecc_halt_constants.h and the halt record's type, read from the BRISC firmware ELF."""

    def __init__(self, fw_elf: ElfFile):
        def value(name: str) -> int:
            enum_value = fw_elf.get_enum_value(name)
            assert enum_value is not None, f"{name} is not in the BRISC firmware ELF"
            return int(enum_value)

        def constant(name: str) -> int:
            constant_value = fw_elf.get_constant(name)
            assert isinstance(constant_value, int), f"{name} is not in the BRISC firmware ELF"
            return constant_value

        self.view_mask = value("EccCtrl::ECC_CTRL_VIEW_MASK")
        # ECC_STATUS holds the L1 counts in both of these views.
        self.count_views = (value("EccView::L1_AND_LOCAL_MEM_COUNTS"), value("EccView::L1_COUNTS"))
        self.dbe_count_mask = value("EccStatus::ECC_DBE_COUNT_MASK")
        self.dbe_overflow_mask = value("EccStatus::ECC_DBE_OVERFLOW_MASK")
        self.sbe_count_mask = value("EccStatus::ECC_SBE_COUNT_MASK")
        self.sbe_count_shift = value("EccStatus::ECC_SBE_COUNT_SHIFT")
        # The last L1 error, as BRISC's handler copies it into its halt record.
        self.last_error_valid_mask = value("EccStatus::ECC_LAST_ERR_VALID_MASK")
        self.last_error_banks_mask = value("EccStatus::ECC_LAST_ERR_BANKS_MASK")
        self.last_error_banks_shift = value("EccStatus::ECC_LAST_ERR_BANKS_SHIFT")
        self.last_error_row_mask = value("EccStatus::ECC_LAST_ERR_ROW_MASK")
        self.banks = constant("l1_ecc_banks")
        self.word_bytes = constant("l1_ecc_word_bytes")
        self.reason_uncorrected = constant("L1_ECC_HALT_REASON_DBE")
        self.reason_unexpected = constant("L1_ECC_HALT_REASON_UNEXPECTED")
        # The type is a view into the ELF's debug information, which lives only as long as the ELF object does.
        self.fw_elf = fw_elf
        self.halt_record_type = fw_elf.find_die_by_name("l1_ecc_halt_msg_t")
        assert self.halt_record_type is not None, "l1_ecc_halt_msg_t is not in the BRISC firmware ELF"


@dataclass
class L1EccRow:
    uncorrected: int = triage_field("Uncorrected (double-bit)")
    corrected: int = triage_field("Corrected (single-bit)")
    halt: str | None = triage_field("Halt")
    ecc_ctrl: int = triage_field("ECC_CTRL", hex_serializer)
    ecc_status: int = triage_field("ECC_STATUS", hex_serializer)


@dataclass
class HaltRecord:
    uncorrected: int
    corrected: int
    cause: str


def last_error_location(constants: L1EccConstants, banks_0_15_word: int, banks_16_31_word: int) -> str:
    """Where the last L1 error was, from the two words that hold its bank as one bit of 32 and its row."""
    banks_0_15 = (banks_0_15_word & constants.last_error_banks_mask) >> constants.last_error_banks_shift
    banks_16_31 = (banks_16_31_word & constants.last_error_banks_mask) >> constants.last_error_banks_shift
    if not banks_0_15_word & constants.last_error_valid_mask or not banks_0_15 | banks_16_31:
        return "an unknown location"
    one_hot = banks_0_15 or banks_16_31
    bank = (one_hot & -one_hot).bit_length() - 1 + (0 if banks_0_15 else constants.banks // 2)
    row = banks_0_15_word & constants.last_error_row_mask
    return f"bank {bank} row {row} (L1 {(row * constants.banks + bank) * constants.word_bytes:#x})"


def read_halt_record(location: OnChipCoordinate, constants: L1EccConstants, address: int) -> HaltRecord | None:
    """The record BRISC's handler wrote before it halted the tile, or None if it has not written one."""
    record = ElfVariable(constants.halt_record_type, address, create_l1_memory_access(location))

    def field(name: str) -> int:
        return int(record.get_member(name).read_value())

    # The device open zeroed the record and the handler writes the reason after the fields read here.
    reason = field("reason")
    if reason == 0:
        return None
    if reason == constants.reason_uncorrected:
        cause = "an uncorrected L1 error at " + last_error_location(
            constants, field("last_l1_error_banks_0_15"), field("last_l1_error_banks_16_31")
        )
    elif reason == constants.reason_unexpected:
        cause = "an unexpected interrupt"
    else:
        cause = f"reason {reason:#x}, which this script does not know"
    counts = field("l1_counts")
    return HaltRecord(
        uncorrected=counts & constants.dbe_count_mask,
        corrected=(counts & constants.sbe_count_mask) >> constants.sbe_count_shift,
        cause=f"{cause}, program {field('program_id')}",
    )


def check_l1_ecc(
    location: OnChipCoordinate, constants: L1EccConstants, halt_addresses: dict[int, int]
) -> L1EccRow | None:
    # No address means this device's firmware has no L1 ECC halt. A simulator is one such device, and it exits on
    # any access to the ECC registers.
    halt_address = halt_addresses.get(location.device.unique_id)
    if not halt_address:
        return None
    register_store = location.noc_block.get_register_store()
    ecc_ctrl = register_store.read_register("RISCV_DEBUG_REG_ECC_CTRL")
    ecc_status = register_store.read_register("RISCV_DEBUG_REG_ECC_STATUS")

    record = read_halt_record(location, constants, halt_address)
    if record is not None:
        log_check_location(
            location,
            False,
            f"BRISC's L1 ECC handler halted this tile: {record.cause}. The counts are from its halt record.",
        )
        return L1EccRow(record.uncorrected, record.corrected, record.cause, ecc_ctrl, ecc_status)
    if ecc_ctrl & constants.view_mask not in constants.count_views:
        return None
    # A status read while BRISC's handler had another view selected is not the counts. See the description.
    if register_store.read_register("RISCV_DEBUG_REG_ECC_STATUS") != ecc_status:
        return None

    uncorrected = ecc_status & constants.dbe_count_mask
    uncorrected_wrapped = bool(ecc_status & constants.dbe_overflow_mask)
    corrected = (ecc_status & constants.sbe_count_mask) >> constants.sbe_count_shift
    log_check_location(
        location,
        uncorrected == 0 and not uncorrected_wrapped,
        f"[error]{uncorrected}[/] uncorrected (double-bit) L1 error{'' if uncorrected == 1 else 's'}"
        + (f" (the count wrapped past {constants.dbe_count_mask})" if uncorrected_wrapped else "")
        + " since the firmware last cleared the counts - wrong data was read from L1.",
    )

    if uncorrected or uncorrected_wrapped or corrected:
        return L1EccRow(uncorrected, corrected, None, ecc_ctrl, ecc_status)
    return None


def run(args, context: Context):
    run_checks = get_run_checks(args, context)
    metal_device_id_mapping = get_metal_device_id_mapping(args, context)
    halt_addresses = {
        metal_device_id_mapping.get_unique_id(build_env.metalDeviceId): build_env.buildInfo.l1EccHaltAddr
        for build_env in get_inspector_data(args, context).getAllBuildEnvs().buildEnvs
    }
    # Without the halt the firmware ELF does not hold the constants either.
    if not any(halt_addresses.values()):
        return None
    constants = L1EccConstants(get_dispatcher_data(args, context)._dm0_elf)
    return run_checks.run_per_block_check(
        lambda location: check_l1_ecc(location, constants, halt_addresses),
        block_filter="tensix",
    )


if __name__ == "__main__":
    run_script()
