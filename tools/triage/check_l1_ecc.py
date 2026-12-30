#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    check_l1_ecc

Description:
    Blackhole Tensix tiles that the firmware halted on an uncorrected (double-bit) L1 memory error: wrong
    data was read from L1. BRISC's interrupt handler writes a halt record (l1_ecc_halt_slot) into L1
    before it halts the tile. The script reads that record on every tile and fails the check for a tile
    that has one, with the reason, the place of the error and the program that was running.

    The error counts in ECC_STATUS are not used. The L1 scrubber also reads rows that have no memory
    behind them and counts false errors there, and only the handler tells those from real ones.

    A firmware built without the halt (off Blackhole, with TT_METAL_DISABLE_L1_ECC_HALT, or on a
    simulator) has no halt record, and the script reports nothing.

Owner:
    onenezicTT
"""

from ttexalens.context import Context
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.elf import ElfFile
from ttexalens.memory_access import create_l1_memory_access

from dispatcher_data import run as get_dispatcher_data
from run_checks import run as get_run_checks
from triage import ScriptConfig, log_check_location, run_script

script_config = ScriptConfig(depends=["run_checks", "dispatcher_data"])

HALT_SLOT_VARIABLE = "l1_ecc_halt_slot"


class L1EccConstants:
    """Values from hostdev/l1_ecc_halt_constants.h, read from the BRISC firmware ELF."""

    def __init__(self, fw_elf: ElfFile):
        def value(name: str) -> int:
            enum_value = fw_elf.get_enum_value(name)
            assert enum_value is not None, f"{name} is not in the BRISC firmware ELF"
            return int(enum_value)

        def constant(name: str) -> int:
            constant_value = fw_elf.get_constant(name)
            assert isinstance(constant_value, int), f"{name} is not in the BRISC firmware ELF"
            return constant_value

        # The last L1 error, as BRISC's handler copies it into its halt record.
        self.last_error_valid_mask = value("EccStatus::ECC_LAST_ERR_VALID_MASK")
        self.last_error_banks_mask = value("EccStatus::ECC_LAST_ERR_BANKS_MASK")
        self.last_error_banks_shift = value("EccStatus::ECC_LAST_ERR_BANKS_SHIFT")
        self.last_error_row_mask = value("EccStatus::ECC_LAST_ERR_ROW_MASK")
        self.banks = constant("l1_ecc_banks")
        self.word_bytes = constant("l1_ecc_word_bytes")
        self.reason_uncorrected = constant("L1_ECC_HALT_REASON_DBE")
        self.reason_unexpected = constant("L1_ECC_HALT_REASON_UNEXPECTED")
        self.fw_elf = fw_elf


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


def check_l1_ecc(location: OnChipCoordinate, constants: L1EccConstants) -> None:
    record = constants.fw_elf.get_global(HALT_SLOT_VARIABLE, create_l1_memory_access(location)).record

    def field(name: str) -> int:
        return int(record.get_member(name).read_value())

    # The device open zeroed the record and the handler writes the reason after the fields read here.
    reason = field("reason")
    if reason == 0:
        return
    if reason == constants.reason_uncorrected:
        cause = "an uncorrected L1 error at " + last_error_location(
            constants, field("last_l1_error_banks_0_15"), field("last_l1_error_banks_16_31")
        )
    elif reason == constants.reason_unexpected:
        cause = "an unexpected interrupt"
    else:
        cause = f"reason {reason:#x}, which this script does not know"
    log_check_location(
        location, False, f"BRISC's L1 ECC handler halted this tile: {cause}, program {field('program_id')}."
    )


def run(args, context: Context):
    run_checks = get_run_checks(args, context)
    fw_elf = get_dispatcher_data(args, context)._dm0_elf
    # A firmware built without the L1 ECC halt has neither the variable nor the constants.
    if not fw_elf.find_die_by_name(HALT_SLOT_VARIABLE):
        return None
    constants = L1EccConstants(fw_elf)
    return run_checks.run_per_block_check(lambda location: check_l1_ecc(location, constants), block_filter="tensix")


if __name__ == "__main__":
    run_script()
