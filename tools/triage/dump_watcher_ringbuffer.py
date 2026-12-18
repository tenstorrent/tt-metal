#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    dump_watcher_ringbuffer [--skip-watcher-enabled-check]

Options:
    --skip-watcher-enabled-check  Dump the ring buffer without checking whether watcher was enabled in the run.

Description:
    Dump the watcher ring buffer of every core that has entries, newest entry first. Kernels push entries with the
    WATCHER_RING_BUFFER_PUSH macro, which compiles to nothing unless watcher is enabled.
    On Wormhole the processors of a core share the buffer and nothing records which one pushed an entry. On Blackhole
    and Quasar each entry shows the processor that pushed it.
    Quasar Tensix cores keep the head of the buffer in NEO cluster semaphore 31. It is read only when the core's
    mailbox says watcher is on and the run did not disable the ring buffer: only then has the firmware initialized the
    semaphore, and reading it before that raises a hardware error. Otherwise a warning says the entries are listed by
    slot, not newest first.
    Skipped by default when watcher was not enabled; use --skip-watcher-enabled-check to run anyway.

Owner:
    jbaumanTT
"""

from collections.abc import Callable
from dataclasses import dataclass
import struct

from triage import ScriptConfig, TTTriageError, log_warning_location, run_script, triage_field
from run_checks import run as get_run_checks, RunChecks
from dispatcher_data import run as get_dispatcher_data, DispatcherData
from configuration_provider import run as get_configuration
from ttexalens.coordinate import OnChipCoordinate
from ttexalens.context import Context


script_config = ScriptConfig(
    depends=["run_checks", "dispatcher_data"],
)

# watcher_enable_msg_t::WatcherEnabled (hostdev/dev_msgs.h). The host writes it into every core's mailbox at init when
# watcher is on, from the same option that builds the firmware with watcher (watcher_server.cpp).
WATCHER_ENABLED = 3

# What the mailbox's debug_ring_buf bytes hold (hostdev/debug_ring_buffer_common.h). Both layouts start with 4 bytes:
# Wormhole's int16 current_ptr (-1 until the first push) and uint16 wrapped, then a data word per slot; Blackhole's and
# Quasar's uint32 head, then a (data, write_id) pair per slot.
RING_BUFFER_HEADER_SIZE = 4
SPSC_SLOT_SIZE = 4
MPSC_SLOT_SIZE = 8

# Quasar Tensix cores keep the head in NEO cluster semaphore 31, not in the mailbox
# (TENSIX_GLOBAL_REGS_SEMAPHORE_REGS_SEMAPHORE_31__REG_ADDR, tensix_neo_reg.h). A read at +4*(inc+8) posts inc and
# returns the value from before it, so this one posts 0 and returns the head without changing it, as the watcher reads
# it (api/debug/ring_buffer.h). Like any post, it faults on a semaphore that was never initialized.
QUASAR_RING_BUFFER_HEAD_PEEK_ADDRESS = 0x018407C0 + 4 * (0 + 8)

# Who pushed an entry, by the hardware thread index it records (internal/hw_thread.h), named the way triage names cores.
BLACKHOLE_PROCESSORS = {
    "tensix": ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"],
    "idle_eth": ["erisc0", "erisc1"],
    "active_eth": ["erisc0", "erisc1"],
    "dram": ["drisc"],
}
QUASAR_DM_COUNT = 8
QUASAR_NEO_COUNT = 4
QUASAR_TRISCS_PER_NEO = 4


@dataclass
class RingBufferEntry:
    value: int
    # None on Wormhole, whose ring buffer does not record it
    processor: str | None

    def __str__(self) -> str:
        value = f"0x{self.value:08X}"
        return value if self.processor is None else f"{self.processor}: {value}"


@dataclass
class DumpRingBufferData:
    proc: str = triage_field("Proc")
    # Newest first
    debug_ring_buffer: list[RingBufferEntry] = triage_field("debug_ring_buffer")


def slot_count(size: int, slot_size: int) -> int:
    count, remainder = divmod(size - RING_BUFFER_HEADER_SIZE, slot_size)
    # The firmware picks a slot by masking the head, so the count is a power of two.
    if count <= 0 or remainder != 0 or count & (count - 1) != 0:
        raise TTTriageError(
            f"The {size}-byte watcher ring buffer does not hold a power-of-two number of {slot_size}-byte slots."
        )
    return count


def spsc_entries(raw: bytes | bytearray) -> list[RingBufferEntry]:
    """Wormhole's entries, newest first, as the watcher prints them (FormatRingBuffer, debug_helpers.hpp)."""
    capacity = slot_count(len(raw), SPSC_SLOT_SIZE)
    current_ptr, wrapped = struct.unpack_from("<hH", raw)
    if current_ptr == -1:
        return []
    if not 0 <= current_ptr < capacity:
        raise TTTriageError(f"Watcher ring buffer index {current_ptr} is outside its {capacity} slots.")
    data = struct.unpack_from(f"<{capacity}I", raw, RING_BUFFER_HEADER_SIZE)
    count = capacity if wrapped else current_ptr + 1
    return [RingBufferEntry(data[(current_ptr - i) % capacity], None) for i in range(count)]


def mpsc_slots(raw: bytes | bytearray) -> list[tuple[int, int]]:
    """Blackhole's and Quasar's (data, write_id) slots. write_id is the pusher's hardware thread index + 1, or 0 in a
    slot never written."""
    slot_count(len(raw), MPSC_SLOT_SIZE)
    return list(struct.iter_unpack("<II", raw[RING_BUFFER_HEADER_SIZE:]))


def mpsc_entries(slots: list[tuple[int, int]], head: int, name_of: Callable[[int], str]) -> list[RingBufferEntry]:
    """Newest first: walk back from the slot before the head, as the watcher does (DumpMpscRingBuffer,
    watcher_device_reader.cpp). Every slot is checked, since on Quasar the head restarts at 0 before its semaphore
    saturates."""
    entries = []
    for i in range(len(slots)):
        value, write_id = slots[(head - 1 - i) % len(slots)]
        if write_id != 0:
            entries.append(RingBufferEntry(value, name_of(write_id - 1)))
    return entries


def processor_name(location: OnChipCoordinate, block_type: str, thread_index: int, is_2_erisc_mode: bool) -> str:
    if location.device.is_quasar():
        if block_type == "tensix":
            # DM0-7 are 0-7, then TRISC t of NEO n is 8 + 4n + t.
            if thread_index < QUASAR_DM_COUNT:
                return f"rocket{thread_index}"
            neo, trisc = divmod(thread_index - QUASAR_DM_COUNT, QUASAR_TRISCS_PER_NEO)
            if neo < QUASAR_NEO_COUNT:
                return f"trisc{trisc} (NEO {neo})"
    elif block_type == "active_eth" and not is_2_erisc_mode:
        # In 1-ERISC mode base firmware keeps ERISC0, and the one processor, index 0, runs on ERISC1 (bh_hal.cpp).
        if thread_index == 0:
            return "erisc1"
    elif thread_index < len(BLACKHOLE_PROCESSORS.get(block_type, [])):
        return BLACKHOLE_PROCESSORS[block_type][thread_index]
    return f"processor {thread_index}"


def quasar_head_unreadable_reason(
    block_type: str, watcher_enable: int, ring_buffer_disabled: bool | None
) -> str | None:
    """Why semaphore 31 must not be read, or None if it can be. DM0 firmware initializes it only when built with
    watcher and its ring buffer (dm.cc), and a read before that raises GLOBAL_SEMAPHORES POST_ON_UNINITIALIZED
    (error_handling.h)."""
    if block_type != "tensix":
        return f"triage reads it on Tensix cores only, not on {block_type} cores"
    if watcher_enable != WATCHER_ENABLED:
        return "the core's mailbox says watcher is off, so the firmware has not initialized it"
    if ring_buffer_disabled is None:
        return "the run's watcher settings are unavailable, so it may not be initialized"
    if ring_buffer_disabled:
        return "the run disabled the ring buffer, so the firmware has not initialized it"
    return None


def read_ring_buffer(
    location: OnChipCoordinate,
    dispatcher_data: DispatcherData,
    run_checks: RunChecks,
    ring_buffer_disabled: bool | None,
) -> DumpRingBufferData | None:
    """Read a core's ring buffer. None if it is empty or the core runs no firmware."""
    block_type = run_checks.get_block_type(location)
    riscs = location.noc_block.all_riscs
    # Wormhole and Quasar DRAM cores have no processor, and a build can leave Blackhole's DRISC unprogrammed.
    if len(riscs) == 0 or not dispatcher_data.risc_enabled(riscs[0].risc_location.risc_name):
        return None
    mailboxes = dispatcher_data.get_cached_core_data(riscs[0].risc_location).mailboxes
    if mailboxes is None:
        raise TTTriageError("Mailboxes could not be read.")

    # The cached mailboxes are a copy from when they were first read: take the addresses from them, the values from L1.
    l1 = dispatcher_data.l1_memory_access(location)
    ring_buffer = mailboxes.watcher.debug_ring_buf
    raw = bytearray(ring_buffer.get_size())
    l1.read(ring_buffer.get_address(), raw)

    device = location.device
    if device.is_wormhole():
        entries = spsc_entries(raw)
    elif device.is_blackhole() or device.is_quasar():
        slots = mpsc_slots(raw)
        if all(write_id == 0 for _, write_id in slots):
            return None
        if device.is_blackhole():
            (head,) = struct.unpack_from("<I", raw)
        else:
            enable = bytearray(4)
            l1.read(mailboxes.watcher.enable.get_address(), enable)
            reason = quasar_head_unreadable_reason(block_type, int.from_bytes(enable, "little"), ring_buffer_disabled)
            if reason is None:
                # tt-exalens does not list the semaphores among the regions safe to access.
                head = location.noc_read32(QUASAR_RING_BUFFER_HEAD_PEEK_ADDRESS, safe_mode=False)
            else:
                # Where the watcher starts when it has not read the head (watcher_device_reader.cpp).
                head = 0
                log_warning_location(
                    location,
                    f"Watcher ring buffer head (NEO cluster semaphore 31) not read: {reason}. "
                    "Its entries are listed by slot, not newest first.",
                )
        is_2_erisc_mode = dispatcher_data.is_2_erisc_mode()
        entries = mpsc_entries(
            slots, head, lambda thread_index: processor_name(location, block_type, thread_index, is_2_erisc_mode)
        )
    else:
        raise TTTriageError("The watcher ring buffer layout of this architecture is not known.")

    if len(entries) == 0:
        return None
    return DumpRingBufferData(proc=block_type, debug_ring_buffer=entries)


def ring_buffer_disabled_in_run(args, context: Context) -> bool | None:
    """Whether the run disabled the ring buffer (TT_METAL_WATCHER_DISABLE_RING_BUFFER), None if unknown."""
    try:
        features = get_configuration(args, context).get("watcher_disabled_features")
    except Exception:
        # No Inspector configuration to tell.
        return None
    if features is None:
        return None
    # Inspector joins the disabled features with ", ", or reports "(empty)" (inspector/data.cpp).
    return "RING_BUFFER" in (feature.strip() for feature in features.split(","))


def run(args, context: Context):
    """Entry point for triage framework."""
    if not args["--skip-watcher-enabled-check"]:
        config = get_configuration(args, context)
        if not config.get_bool("watcher_enabled"):
            return None

    run_checks = get_run_checks(args, context)
    dispatcher_data = get_dispatcher_data(args, context)
    ring_buffer_disabled = ring_buffer_disabled_in_run(args, context)
    BLOCK_TYPES_TO_CHECK = ["tensix", "idle_eth", "active_eth", "dram"]
    return run_checks.run_per_block_check(
        lambda location: read_ring_buffer(location, dispatcher_data, run_checks, ring_buffer_disabled),
        block_filter=BLOCK_TYPES_TO_CHECK,
    )


if __name__ == "__main__":
    run_script()
