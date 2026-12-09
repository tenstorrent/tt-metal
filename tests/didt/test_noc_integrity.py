# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""NOC data integrity on OpTestBase: finds NOC paths that corrupt data or hang, and names the chip, source, destination
and NOC affected. It replaces the deployment C++ NOC test (its Noc00 and Noc01 cases are the eth and tensix cases here).

On OpTestBase the screen gets the didt harness: determinism checks against a reference and the VF
sweep (--didt-vf-sweep, --enable-vdd-offsets). Each pass is also judged on its own (status and mismatch counts in every
result record), so there is no separate reference phase: the first run of the loop, and of every VF sweep point after
its AICLK/VDD are set, is the reference (OpTestBase.reference_from_loop). The device kernel is the deployment one
(tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp); everything on the host is here.

Per chip, on NOC0 and then NOC1, every source core writes six data patterns (walking 1s/0s, checkerboard and inverse,
address, PRBS) to its own slice of every destination, reads them back and compares on the device, once per
transaction type. A transaction type (noc_integrity_types.hpp NOC_TXN_*) is a unicast VC 0-3, unlinked or linked (every
packet of the slice but the last holds the VC), at the full packet size or at one 64 B flit; the read-back uses the same
VC and packet size. One OpTestBase iteration is one such full pass. A destination pair fails on any mismatch, a
write/read barrier timeout, or not being reached at all.

Cases (the `case` parameter):
  eth         every Ethernet core, active and idle, as a source, to every destination; one transaction type
              (NOC_TEST_VC, unlinked, full packet), burst 8. Qualifies the system, finds bad Ethernet-core NOC paths.
  tensix      the four corner Tensix cores to every destination; one transaction type, burst 8. Tells a source-side
              fault from a destination-side one.
  eth_txns    as eth, with all 16 transaction types and burst 1 (the C++ test's Noc00 since #66133).
  tensix_all  every Tensix core to every Ethernet core, and the four corners to every destination too; all 16
              transaction types, burst 1 (the C++ test's Noc01 since #66133). Covers Tensix-to-Ethernet paths.
  tensix_mcast  multicast: every Tensix core to its next core in each NOC's direction (NOC0 east and south, NOC1 west
              and north): a chain over every router hop between neighbours, through harvested and non-worker
              columns (SYS-5241); the four corners to the whole grid, their own row and column, and the opposite
              row and column. All 16 multicast transaction types, burst 1. Every core that receives is read back.
  pcie_mcast  multicast from the host through each chip's PCIe tile, as firmware load sends binaries and launch
              messages: each pattern as a slice and a 4-byte flag to the Tensix grid, its first and last row and
              column, every core read back by the host, NOC0 then NOC1 (NOC_TEST_PCIE_NOCS=0: NOC0 only, as firmware
              load uses it). No kernel runs.
  eth_mcast   multicast from every Ethernet core, idle and active, to the whole Tensix grid (down its own column, then
              along every row: the only multicast traffic on the links under an Ethernet tile, harvested columns
              included), one Ethernet core at a time per chip; the 8 types without loopback, burst 1.
The eth and multicast cases need TT_METAL_SLOW_DISPATCH_MODE=1. Destinations: every Tensix core (rows limited by
NOC_TEST_TENSIX_ROWS, which limits the tensix_all sources too), the free L1 of every Ethernet core, and every DRAM bank
(addressed by bank through the firmware's per-NOC bank table). Each source writes to its own slot in every destination;
when the sources' slots do not all fit in Ethernet L1, sources run in waves that reuse the slots.
On Blackhole also, wherever they can be tested safely: host memory through the PCIe tile (slow dispatch, packets of at
most 16 KB), ARC's telemetry table (read only, compared with the host's copy; watcher off) and the X280 tiles' LIM
(cores held in reset, watcher off, packets of at most 4 KB), these three on the unlinked transaction types only.
NOC_TEST_PCIE, NOC_TEST_ARC and NOC_TEST_X280: 0 off, 1 fail when unsafe, 2 skip with a warning (the default).
NOC_TEST_DRAM_ALL_NIUS=1 (opt-in) adds the other GDDR NIUs: it needs DRISC firmware off since the last chip reset
(TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0), and NOC1 never targets a channel's NOC0 endpoint (SYS-1419).
Like the Tensix and DRAM destinations, these are left out for the tensix_all sources that target Ethernet cores only.

Multicast (tensix_mcast) reaches Tensix cores only. Its transaction types are 16-31 (NOC_TXN_MCAST): linked and 64 B
as for unicast, on VC 4 or VC 5 (the broadcast VCs), with or without loopback (the sender writes its own slot too;
run only where it is inside the rectangle). A rectangle is its cores' bounding box in virtual coordinates, swapped
on NOC1, so it spans the non-worker and harvested columns between them, which neither receive nor ack. Every core in it
acks, so a lost ack is a write timeout on the multicast. The sender's own slot and a core next to each row and column
rectangle are poisoned first and must keep the poison (unless loopback writes the sender's): delivery outside the
rectangle fails too. The cores are read back with unicast reads on VC 1, one record each, like any destination.
Around the data, as production does: each chain ends with a 4-byte flag multicast from the write-register command
buffer (noc_semaphore_set_multicast; a linked chain links its last data packet and the flag closes it), and each group
sends 4 multicast atomic increments per unlinked full-packet type (noc_semaphore_inc_multicast), every counter read
back. A wrong flag or count is a mismatch at "the 4-byte flag" or "the atomic counter" (NOC_TEST_MCAST_FLAGS=0 and
NOC_TEST_MCAST_ATOMICS=0 turn them off). Each launch runs its NOC0 and NOC1 kernels at once, as the 2D matmul does
(NOC_TEST_NOCS_TOGETHER=0: one after the other).
No two multicasts of a launch pass through the same router of its NOC. On Blackhole a multicast with path reservation
(the dataflow API's, and this test's) can lose a flit and hang the NOC when another multicast holds the virtual
channel its reservation needs (tt-isa-documentation BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE). So the hop
chains run in launches whose senders share no router (5 per NOC on a 13-column chip), then each corner's fan-out
runs alone, in batches (noc_mcast_schedule.py; its unit tests need no device). No multicast is to its sender alone,
which never completes with path reservation.

    TT_METAL_SLOW_DISPATCH_MODE=1 pytest -sv tests/didt/test_noc_integrity.py -k "galaxy and eth" \\
      --didt-workload-iterations 20 --determinism-check-interval 5
    # with the clock x VDD sweep:
    TT_METAL_SLOW_DISPATCH_MODE=1 pytest -sv tests/didt/test_noc_integrity.py -k "galaxy and eth" \\
      --determinism-check-interval 5 --didt-vf-sweep --sweep-iterations 20 --enable-vdd-offsets

Every pass is judged, not only the passes at a determinism check: the result records each launch leaves are read while
waiting for it, and a failing record is kept until the next check reads it. The last pass at each VF sweep point and
the run's last pass are checks too (OpTestBase.holds_results), so every pass is judged, at the point it ran at.

Settings: NOC_TEST_ITERATIONS (pattern passes per pair, 1, at least 1),
NOC_TEST_SLICE_SIZE (4096), NOC_TEST_PACKET_SIZE (2048), NOC_TEST_BURST (8 for eth/tensix, 1 for the others),
NOC_TEST_VC (2: the eth/tensix cases' VC), NOC_TEST_TXN_MASK (bit n runs transaction type n; overrides the case's;
bits 16-31, the multicast types, for tensix_mcast only),
NOC_TEST_TENSIX_ROWS (0 = all), NOC_TEST_TIMEOUT_MS (2000), NOC_TEST_EXIT_ON_HANG (1: after naming a wedged chip the
process exits with code 3 instead of closing the mesh, which would wait on it forever). NOC_TEST_DRY_RUN=1 launches no kernels, to check that
every pair then fails.
NOC_TEST_ETH_CHANNELS (e.g. "4,5"; default all) limits the Ethernet sources to those channels, to find the source that
wedges a chip. NOC_TEST_EVERY_TENSIX=1 replaces the case's sources with every Tensix core, each to every destination:
a diagnostic rerun after a failure (didt runner fallback noc_every_tensix), with many more routes into each tile.
It has no effect on tensix_mcast, where every Tensix core already sends.
NOC_TEST_INJECT_TXN=n (test only) flips one read-back bit of transaction type n in every pattern pass, on the chip
NOC_TEST_INJECT_CHIP (metal id; default every chip) and destination NOC_TEST_INJECT_DEST ("x-y" as the kernel gets it:
virtual for cores, 65535-<bank> for a DRAM bank; default every destination), to check what the reports name.
Every launch is logged (DEBUG "NOC integrity: launch ..."): in slow dispatch a launch waits for the
previous one to finish, so a run that dies in launch k died on what launch k-1 started.

That wait covers the whole mesh in one call, so a chip that hangs there is not named. After each launch the test
therefore waits for it itself, one device at a time, by reading that device's own result records for the launch until
every source has finished (NOC_TEST_WAIT_S, default the kernel's worst case plus 30 s). Before each device it logs
(DEBUG) "NOC integrity: waiting on chip <metal id> (<where>) pass <p> NOC<n> batch <b>", and if the wait times out
or a read fails (a hung NOC fails the read with an MMIO timeout) it logs (ERROR) "NOC integrity: chip <metal id>
(<where>) timed out|failed pass <p> NOC<n> batch <b>: ...", then where each unfinished source stopped, and re-raises.
tensix_mcast names its launch after the batch: "(hops 2 of 5)", "(corner 12-9, 1 of 3)".

Output. Every line names a chip as "chip <metal id> (UBB<tray> ASIC<n> /dev/tenstorrent/<N> <PCI BDF>)" (just
"(pci <N>)" if the cluster descriptor cannot be read).
  NOC mismatch  data read back differs from what was written (words, first offset, expected/actual, pattern,
                transaction type, iteration), and every transaction type that read back wrong ("all 16" for a link
                fault, a few for a data- or VC-specific one).
  NOC failure   a write or read barrier timed out (that source then stops; its later destinations are "not run").
  NOC hang      a source that did not finish its launch: the destination, pattern, transaction type and iteration it
                was on, read from its progress words (heartbeat, state), or that it never started. A Tensix source
                whose BRISC tt-metal's L1 ECC handler halted (Blackhole) adds what its halt record says, e.g. an L1
                double-bit error at bank 31 row 2631: an L1 defect, which a run that exits on a hang would not report.
After each check that fails, "NOC FAILURE SUMMARY" groups the failures per chip and NOC: recurring sources (one source
-> several destinations: suspect the source's path), recurring destinations (several sources -> one destination:
suspect the destination's path) and isolated pairs. A hang adds the chip to "wedged chips". On a Blackhole Galaxy,
Ethernet channels 10 and 11 are unused by design: failures there are warnings and are left out of the summary.
A pair's "noc" is the pass; "(runs on NOC1)" follows it where the source's kernel used the other NOC (an active Ethernet
core whose firmware keeps one RISC for itself runs both passes on NOC1).

At the end of a run with failures, "NOC link report" lines sum up every check, per chip and NOC the kernels ran on:
  NOC link report: chip <id> (<where>) NOC<n> <scope>: <k>/<n> pairs fail; types <mask>: <signature>
scope "all", then "dst <kind>" and "src <kind>" per kind with a failure (destinations: tensix, eth, gddr-endpoint = a
DRAM bank through its channel's endpoint for that NOC, which on NOC0 is the MRISC port; gddr-niu = another GDDR NIU,
pcie, arc, x280, tensix-mcast for the cores a multicast reached; sources: eth, tensix), "shape <name>" per multicast
shape with a failure (hop east/west/south/north, grid, row, column, opposite row and column; "<shape> self" and
"<shape> leak" for the poisoned slots), then "endpoint dst|src <label>" for each destination or source with 2 or more
failing pairs, most failing first (at most 16 per chip and NOC, then "endpoints: <k> fail on 2 or more pairs, ..."). Its
k/n tells two faults apart: every pair (k = n) points at the tile's NOC interface or the links that lead only to it;
some pairs only, at a link on the failing pairs' routes (the FAILURE SUMMARY names the pairs). No endpoint lines where
every pair of the chip and NOC failed. mask is the OR of the failing records' transaction types (a timeout: the type
it was on), and the signature names it: "all 16 run", what every failing type shares ("vc 2 only", "linked, 64 B
only"), the one type the case runs, or the list.
"""

import math
import os
import sys
import threading
import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.op_test_base import OpParameter, OpTestBase

from tests.didt.noc_mcast_schedule import Window, corners, fanout_groups, hop_targets, mcast_windows

KERNEL = "tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp"

# Mirrors tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_types.hpp
# status, mismatches, first offset, expected, actual, pattern, iteration, transfers, transaction type, failing types
RESULT_WORDS = 10
STATUS = {0: "not run", 1: "done", 2: "write timeout", 3: "read timeout", 4: "hang", 0xBAD0BAD0: "kernel never ran"}
STATUS_DONE = 1
STATUS_NOT_RUN = 0
STATUS_HANG = 4  # NOC_STATUS_HANG: the C++ host's mark for a stalled source; this test logs it as "NOC hang" instead
STATUS_TIMEOUTS = (2, 3)  # the kernel aborts on a barrier timeout: its later records stay "not run"
CLEAN_RECORD = [STATUS_DONE] + [0] * (RESULT_WORDS - 1)  # what an ignored (unused-channel) pair is compared as
# Transaction types (NOC_TXN_*): bits 0-1 VC, bit 2 linked, bit 3 one 64 B flit instead of the packet size
TXN_VC_MASK, TXN_LINKED, TXN_SMALL, NUM_TXNS, SMALL_PACKET = 0x3, 0x4, 0x8, 16, 64
ALL_TXNS = (1 << NUM_TXNS) - 1
# Multicast types 16-31 (NOC_TXN_MCAST): linked and 64 B as for unicast, bit 0 VC 5 instead of VC 4, bit 1 loopback
TXN_MCAST, TXN_MCAST_VC5, TXN_LOOPBACK, MCAST_VC = 0x10, 0x1, 0x2, 4
MCAST_TXNS = ALL_TXNS << NUM_TXNS
# eth_mcast: no loopback types, since an Ethernet sender is never inside a Tensix rectangle
MCAST_ETH_TXNS = sum(1 << t for t in range(NUM_TXNS, 2 * NUM_TXNS) if not t & TXN_LOOPBACK)
NUM_ANY_TXNS, ANY_TXNS = 2 * NUM_TXNS, ALL_TXNS | MCAST_TXNS  # a record's failing-types word: unicast or multicast
# Multicast entry flags in x, and the poison of the slots that must not receive (noc_integrity_types.hpp NOC_MCAST_*)
MCAST_INSIDE, MCAST_SELF, MCAST_LEAK, MCAST_FIRST, MCAST_POISON = 0x40000, 0x80000, 0x100000, 0x200000, 0x5A5A5A5A
# Multicast sync (noc_integrity_types.hpp NOC_MCAST_SYNC_*): each chain ends with a 4-byte flag multicast, and each
# group sends MCAST_ATOMIC_INCS multicast atomic increments; a slot holds its flag at slice_size and its counter
# MCAST_COUNTER_OFFSET after it, and is MCAST_SYNC_BYTES longer than the slice
MCAST_SYNC_FLAG, MCAST_SYNC_ATOMIC, MCAST_COUNTER_OFFSET, MCAST_SYNC_BYTES, MCAST_ATOMIC_INCS = 1, 2, 16, 64, 4
# Per case: sources, transaction types ("vc": NOC_TEST_VC only, unlinked, full packet; "all": all 16), default burst
CASES = {
    "eth": {"sources": "eth", "txns": "vc", "burst": 8},
    "tensix": {"sources": "corners", "txns": "vc", "burst": 8},
    "eth_txns": {"sources": "eth", "txns": "all", "burst": 1},
    "tensix_all": {"sources": "tensix_all", "txns": "all", "burst": 1},
    "tensix_mcast": {"sources": "mcast", "txns": "mcast", "burst": 1},
    "eth_mcast": {"sources": "eth_mcast", "txns": "mcast_eth", "burst": 1},
    "pcie_mcast": {"sources": "pcie_mcast", "txns": "pcie", "burst": 1},
}
# pcie_mcast: host multicasts through the PCIe tile have one transaction type, whatever the multicast TLB window sends;
# its records carry type PCIE_TXN, which txn_str names for that case only (TXN_NAMES)
PCIE_TXN = NUM_TXNS
TXN_NAMES = {}
STATUS_STALE = 0xBAD0BAD0  # written over every result before a pass: a kernel that never starts cannot pass on old data
# The data patterns, then a record's "pattern" for multicast atomic increments (NOC_PATTERN_ATOMIC)
PATTERNS = ["WalkingOnes", "WalkingZeroes", "Checkerboard", "CheckerboardInv", "Address", "PRBS", "AtomicIncrements"]
DEST_DRAM_BANK = 0xFFFF
DEST_PCIE = 0xFFFE  # x of host memory through the PCIe tile
DEST_READ_ONLY = 0x10000  # x flag: only read, compared with golden words after the destinations (ARC)
DEST_UNLINKED = 0x20000  # x flag: only the unlinked transaction types (X280)

MAX_DESTS = 64  # destinations per kernel launch (Ethernet kernels are limited in runtime args)
# Multicast destination slots by role (tensix_mcast): 2 for the hops a core receives (one per direction), then one per
# corner's fan-out. Per NOC when both NOCs run at once.
MCAST_ROLE_SLOTS = 6
# eth_mcast: an Ethernet kernel takes far more runtime args than the 341-word floor (its kernel-config size, about
# 29 KiB on Blackhole), so an Ethernet sender reads its whole grid back in one launch
MCAST_ETH_MAX_DESTS = 256
ALIGN = 64
UNUSED_GALAXY_ETH_CHANNELS = (10, 11)  # unused by design on a Blackhole Galaxy: failures there are only warnings
MAX_LOGGED_FAILURES = 40
MAX_SUMMARY_ENTRIES = 16  # per recurring source/destination in the summary, and endpoints per chip/NOC in the report
INJECT_ANY = 0xFFFFFFFF  # NOC_INJECT_ANY: no injected fault (transaction type), or any destination (x, y)
RELEASE_S = 60  # how long a wedged run waits for the VF sweep's forces to be released before it exits
# Progress words each source keeps in L1 (noc_integrity_types.hpp NOC_PROGRESS_*), and its states. The last one is the
# address of tt-metal's L1 ECC halt record on a Blackhole Tensix core (0 elsewhere).
PROGRESS_WORDS = 7  # heartbeat, state, destination in the launch, pattern, iteration, transaction type, halt record
PROGRESS_STATE = {0x52554E00: "running", 0x444F4E45: "done", 0x41425254: "aborted"}
# tt-metal's L1 ECC halt record (l1_ecc_halt_msg_t, tt_metal/hw/inc/hostdev/dev_msgs.h), left by a Blackhole Tensix
# BRISC's ECC interrupt handler before it halts the core: reason, ECC_CTRL, L1 counts (DBE [5:0], SBE [14:7]), the last
# L1 error's valid bit [31], banks 0-15 one-hot [27:12] and row [11:0], its banks 16-31 one-hot [27:12], program id.
L1_ECC_HALT_WORDS = 6
L1_ECC_HALT_DBE, L1_ECC_HALT_UNEXPECTED = 0xECC00001, 0xECC00003  # reasons (hostdev/l1_ecc_halt_constants.h)

EXIT_WEDGED = 3  # process exit code when a chip wedges (see _exit_wedged)
SLOW_DISPATCH = os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1"


def env_int(name, default):
    return int(os.environ.get(name, str(default)), 0)


def align(x):
    return (x + ALIGN - 1) // ALIGN * ALIGN


def txn_vc(txn):
    """The VC a transaction type writes on: 0-3 for unicast, the broadcast VC 4 or 5 for multicast."""
    return MCAST_VC + (txn & TXN_MCAST_VC5) if txn & TXN_MCAST else txn & TXN_VC_MASK


def txn_str(txn, packet_size):
    """A transaction type, e.g. "vc 3, linked, 64 B" or "mcast vc 4, loopback, linked, 2048 B"."""
    if txn in TXN_NAMES:
        return TXN_NAMES[txn]
    size = SMALL_PACKET if txn & TXN_SMALL else packet_size
    kind = "mcast " if txn & TXN_MCAST else ""
    loopback = "loopback, " if txn & TXN_MCAST and txn & TXN_LOOPBACK else ""
    return f"{kind}vc {txn_vc(txn)}, {loopback}{'linked, ' if txn & TXN_LINKED else ''}{size} B"


def txns_str(mask, run_mask, packet_size):
    """Every transaction type in mask, e.g. "all 16" (all that ran) or "vc 0, 2048 B; vc 0, linked, 2048 B"."""
    if mask == run_mask and bin(run_mask).count("1") > 1:
        return f"all {bin(run_mask).count('1')}"
    return "; ".join(txn_str(t, packet_size) for t in range(NUM_ANY_TXNS) if mask & (1 << t))


def txn_signature(mask, run_mask, packet_size):
    """The failing transaction types of mask in words: "all 16 run", what every failing type shares ("vc 2 only",
    "linked, 64 B only", with how many of the types run failed), the one type the case runs, or the list."""
    mask &= run_mask
    run, failed = bin(run_mask).count("1"), bin(mask).count("1")
    if not mask:
        return "no type recorded"  # only records that name none: not run, never started
    if run == 1:
        return f"{txn_str(mask.bit_length() - 1, packet_size)}, the only type run"
    if mask == run_mask:
        return f"all {run} run"
    types = [t for t in range(NUM_ANY_TXNS) if mask & (1 << t)]
    shared = []
    if len(vcs := {txn_vc(t) for t in types}) == 1:
        shared.append(f"vc {vcs.pop()}")
    if len(linked := {bool(t & TXN_LINKED) for t in types}) == 1:
        shared.append("linked" if linked.pop() else "unlinked")
    if len(small := {bool(t & TXN_SMALL) for t in types}) == 1:
        shared.append(f"{SMALL_PACKET if small.pop() else packet_size} B")
    if all(t & TXN_MCAST for t in types) and len(loop := {bool(t & TXN_LOOPBACK) for t in types}) == 1:
        shared.append("loopback" if loop.pop() else "no loopback")
    if shared:
        return f"{', '.join(shared)} only ({failed} of {run} run)"
    return f"{failed} of {run} run: {txns_str(mask, run_mask, packet_size)}"


def record_types(record):
    """The transaction types a failing record names: its failing-types mask, else the type a barrier timed out on.
    Only a done or timed-out record names any: a record not run, or one still holding the stale words of a kernel that
    never started (STATUS_STALE in every word), has no words of the kernel's."""
    status, txn, txn_mask = record[0], record[8], record[9]
    if status != STATUS_DONE and status not in STATUS_TIMEOUTS:
        return 0
    if txn_mask & ANY_TXNS:
        return txn_mask & ANY_TXNS
    return 1 << (txn % NUM_ANY_TXNS)


def dst_kind(d):
    """A destination's kind in the link report (see the module docstring)."""
    if d.kind == "mcast":
        return "tensix-mcast"
    if d.kind == "dram":
        return "gddr-endpoint" if d.x == DEST_DRAM_BANK else "gddr-niu"
    return d.kind


def is_clean(record):
    return record[0] == STATUS_DONE and record[1] == 0


def l1_ecc_halt_str(record):
    """What an L1 ECC halt record says, in tt-metal's words (tt_metal/impl/debug/l1_ecc_halt.cpp), e.g. "halted on an
    L1 double-bit error at bank 31 row 2631 (L1 0x148ff0) (program 6, L1 DBE count 1, L1 SBE count 9)", or None when
    the core has not halted. Like tt-metal, assumes the default L1 bank interleave (16 B words, 32 banks)."""
    reason, _, counts, banks_lo, banks_hi, program = record[:L1_ECC_HALT_WORDS]
    if reason == L1_ECC_HALT_UNEXPECTED:
        cause = "an unexpected IRQ 3"
    elif reason != L1_ECC_HALT_DBE:
        return None
    else:
        lo, hi = (banks_lo >> 12) & 0xFFFF, (banks_hi >> 12) & 0xFFFF
        if not banks_lo >> 31 or not lo | hi:
            where = "unknown location"
        else:
            bank = (lo & -lo).bit_length() - 1 if lo else 16 + (hi & -hi).bit_length() - 1
            row = banks_lo & 0xFFF
            where = f"bank {bank} row {row} (L1 {(row * 32 + bank) * 16:#x})"
        cause = f"an L1 double-bit error at {where}"
    return f"halted on {cause} (program {program}, L1 DBE count {counts & 0x3F}, L1 SBE count {(counts >> 7) & 0xFF})"


def l1_ecc_halt_note(halts):
    """The wedged-chips summary's note on sources halted on an L1 ECC error (NocIntegrityTest._l1_ecc_halts)."""
    return f"; L1 ECC halt on src {', '.join(str(s) for s in halts)}" if halts else ""


def core_layout(base, max_dests, slice_size, num_slots, slot_bytes=None, nocs=1):
    """Addresses on a source/destination core: per NOC kernel a progress block, a source pattern and a readback buffer
    ("progress", "src" and "readback" are indexed by NOC: the same address for both unless nocs is 2, when both NOCs'
    kernels run at once), the result records of both NOCs, and num_slots destination slots of slot_bytes each
    (default slice_size)."""
    slot_bytes = slot_bytes or slice_size
    progress = align(base)
    results = progress + nocs * ALIGN
    src = align(results + 2 * max_dests * RESULT_WORDS * 4)
    readback = src + nocs * slice_size
    dest = align(readback + nocs * slot_bytes)

    def per_noc(start, size):
        return [start + (noc if nocs > 1 else 0) * size for noc in (0, 1)]

    return {
        "progress": per_noc(progress, ALIGN),
        "results": results,
        "src": per_noc(src, slice_size),
        "readback": per_noc(readback, slot_bytes),
        "dest": dest,
        "end": dest + num_slots * slot_bytes,
    }


def host_pattern(pattern, iteration, addr, words, seed):
    """A slice the host multicasts (pcie_mcast), in the kernel's six kinds: walking ones and zeroes, checkerboard and
    its inverse, address, PRBS."""
    i = np.arange(words, dtype=np.uint64)
    if pattern in (0, 1):
        v = np.left_shift(np.uint64(1), (i + iteration) % 32)
        v = v if pattern == 0 else ~v
    elif pattern in (2, 3):
        v = np.where(i % 2 == 0, np.uint64(0xAAAAAAAA), np.uint64(0x55555555)) ^ np.uint64(0xFFFFFFFF * (pattern == 3))
    elif pattern == 4:
        v = np.uint64(addr // 4) + i + np.uint64(iteration * 0x01010101)
    else:
        v = np.random.default_rng(seed).integers(0, 1 << 32, words, dtype=np.uint64)
    return (v & np.uint64(0xFFFFFFFF)).astype(np.uint32)


class Source:
    def __init__(self, kind, logical, virtual, active=False, channel=-1, eth_dests_only=False):
        self.kind = kind  # "eth" or "tensix"
        self.logical = logical
        self.virtual = virtual
        self.active = active
        self.channel = channel
        self.eth_dests_only = eth_dests_only  # tensix_all: a non-corner Tensix source targets Ethernet cores only
        self.slot = None  # this source's slot in every destination, within its wave
        self.wave = 0
        self.extra = [[], []]  # per NOC: destinations from ExperimentalGetNocTestEndpoints, after dests

    def noc_dests(self, noc):
        return self.dests + self.extra[noc]

    def __str__(self):
        if self.kind == "pcie":
            return "pcie [the host, through the PCIe tile]"
        if self.kind == "eth":
            return f"eth ch {self.channel} [{'active' if self.active else 'idle'}, logical {self.logical.x}-{self.logical.y}]"
        return f"tensix [logical {self.logical.x}-{self.logical.y}, virtual {self.virtual.x}-{self.virtual.y}]"


class Dest:
    via = ""  # how a multicast reached it (McastEntry), after the destination in the log lines

    def __init__(self, kind, x, y, label, channel=-1, logical=None):
        self.kind = kind  # "eth", "tensix", "dram" or "mcast"
        self.x, self.y = x, y  # NOC coordinate, or (DEST_DRAM_BANK, bank) for DRAM
        self.label = label
        self.channel = channel
        self.logical = logical

    def __str__(self):
        return self.label


class McastEntry(Dest):
    """A core read back after a multicast (tensix_mcast), at its virtual x and y: the group's rectangle (virtual, NoC0
    order), its acks (the cores in it other than the sender), the MCAST_* flags, the shape, e.g. "row" ("row self"
    for the sender's own slot, "row leak" for the core outside that must keep its poison), and its group's slot."""

    def __init__(self, x, y, label, rect, acks, flags, shape, slot):
        super().__init__("mcast", x, y, label)
        self.rect, self.acks, self.flags, self.shape = rect, acks, flags, shape
        self.slot = slot  # its group's destination slot (MCAST_ROLE_SLOTS), the same address in every core
        self.via = f" by {shape}"

    def words(self, addr):
        """Its NOC_MCAST_ENTRY_WORDS runtime words (noc_integrity_types.hpp)."""
        x0, y0, x1, y1 = self.rect
        return [self.x | self.flags, self.y | self.acks << 16, addr, x0 | y0 << 8 | x1 << 16 | y1 << 24]


class NocIntegrityTest(OpTestBase):
    # Every chip has its own Ethernet cores and result records: no cross-device majority reference.
    outputs_identical_across_devices = False
    # Every pass judges itself (output_failures): no separate reference phase. The first run at each VF point is its
    # reference, after that point's AICLK/VDD are set, so a launch that wedges a chip is caught at the point under test.
    reference_from_loop = True
    # The activation is unused: one is enough (no reference runs for nine identical extra activations)
    determinism_activations = 1
    # The waits latch every launch's records until a check reads them: OpTestBase checks the last pass of each VF point
    # and of the run too, so no pass goes unjudged or is judged at the next point's clock
    holds_results = True

    def __init__(self, mesh_device, case, *args, **kwargs):
        super().__init__(mesh_device, *args, **kwargs)
        self.case = case
        self.every_tensix = env_int("NOC_TEST_EVERY_TENSIX", 0) == 1
        self.mcast = CASES[case]["sources"] in ("mcast", "eth_mcast")  # every core of its kind already sends there
        self.pcie_mcast = CASES[case]["sources"] == "pcie_mcast"  # the host multicasts; no kernel runs
        # pcie_mcast: NOC0 (firmware load multicasts on it), then NOC1; NOC_TEST_PCIE_NOCS=0 for NOC0 only
        self.pcie_nocs = tuple(int(n) for n in os.environ.get("NOC_TEST_PCIE_NOCS", "0,1").split(",") if n.strip())
        TXN_NAMES.clear()
        if self.pcie_mcast:
            TXN_NAMES[PCIE_TXN] = "host multicast through the PCIe tile"
        # What the multicast cases send around their data, as production does: NOC_TEST_MCAST_FLAGS=0 / _ATOMICS=0 drop
        # the 4-byte flag that ends each chain / the multicast atomic increments
        self.mcast_sync = (
            (MCAST_SYNC_FLAG if env_int("NOC_TEST_MCAST_FLAGS", 1) else 0)
            | (MCAST_SYNC_ATOMIC if env_int("NOC_TEST_MCAST_ATOMICS", 1) else 0)
            if self.mcast
            else (MCAST_SYNC_FLAG if self.pcie_mcast else 0)  # firmware load multicasts 4-byte messages too
        )
        self.sources_kind = "every_tensix" if self.every_tensix and not self.mcast else CASES[case]["sources"]
        self.p = {
            "iterations": env_int("NOC_TEST_ITERATIONS", 1),
            "slice_size": env_int("NOC_TEST_SLICE_SIZE", 4096),
            "timeout_ms": env_int("NOC_TEST_TIMEOUT_MS", 2000),
            "packet_size": env_int("NOC_TEST_PACKET_SIZE", 2048),
            "burst": env_int("NOC_TEST_BURST", CASES[case]["burst"]),
            "vc": env_int("NOC_TEST_VC", 2),
            "tensix_rows": env_int("NOC_TEST_TENSIX_ROWS", 0),
            "dram_all_nius": env_int("NOC_TEST_DRAM_ALL_NIUS", 0),
            "pcie": env_int("NOC_TEST_PCIE", 2),
            "arc": env_int("NOC_TEST_ARC", 2),
            "x280": env_int("NOC_TEST_X280", 2),
        }
        channels = os.environ.get("NOC_TEST_ETH_CHANNELS")
        self.eth_channels = {int(c) for c in channels.split(",") if c.strip()} if channels else None
        self.passes = 0
        # Zero pattern passes or a zero packet size would run no transfers (or never end a slice) yet look like a pass
        assert self.p["iterations"] >= 1, "NOC_TEST_ITERATIONS must be at least 1"
        assert (
            self.p["slice_size"] > 0 and self.p["slice_size"] % ALIGN == 0
        ), "NOC_TEST_SLICE_SIZE must be a positive multiple of 64"
        assert (
            self.p["packet_size"] > 0 and self.p["packet_size"] % 16 == 0
        ), "NOC_TEST_PACKET_SIZE must be a positive multiple of 16"
        assert self.p["burst"] >= 1, "NOC_TEST_BURST must be at least 1"
        assert 0 <= self.p["vc"] < 4, "NOC_TEST_VC must be a unicast VC (0-3)"
        # The eth/tensix cases keep the original screen: one transaction type (NOC_TEST_VC, unlinked, full packet)
        default_mask = {"all": ALL_TXNS, "mcast": MCAST_TXNS, "mcast_eth": MCAST_ETH_TXNS, "pcie": 1 << PCIE_TXN}.get(
            CASES[case]["txns"], 1 << self.p["vc"]
        )
        self.txn_mask = env_int("NOC_TEST_TXN_MASK", default_mask)
        case_txns = MCAST_TXNS if self.mcast else (1 << PCIE_TXN if self.pcie_mcast else ALL_TXNS)
        assert self.txn_mask and not self.txn_mask & ~case_txns, f"NOC_TEST_TXN_MASK must select from {case_txns:#x}"
        # NOC_TEST_INJECT_*: a test-only fault (transaction type, chip, destination x-y), INJECT_ANY where not set
        self.inject_txn = env_int("NOC_TEST_INJECT_TXN", INJECT_ANY)
        assert self.inject_txn == INJECT_ANY or 0 <= self.inject_txn < NUM_ANY_TXNS, "NOC_TEST_INJECT_TXN must be 0-31"
        self.inject_chip = env_int("NOC_TEST_INJECT_CHIP", -1)
        dest = os.environ.get("NOC_TEST_INJECT_DEST")
        self.inject_xy = tuple(int(v, 0) for v in dest.split("-")) if dest else (INJECT_ANY, INJECT_ANY)
        assert len(self.inject_xy) == 2, "NOC_TEST_INJECT_DEST is the destination's x-y as the kernel gets it"
        if self.inject_txn != INJECT_ANY:
            logger.warning(
                f"NOC integrity: NOC_TEST_INJECT_TXN={self.inject_txn}: a test-only fault on "
                f"{txn_str(self.inject_txn, self.p['packet_size'])} (chip "
                f"{'every' if self.inject_chip < 0 else self.inject_chip}, destination {dest or 'every'})"
            )
        # Records each launch leaves, latched between determinism checks (see _latch): a failure in a pass that is not
        # a check still reaches the next check. (device_id, source index, noc, destination index) -> record
        self.latched = {}
        # Every pair that failed at a check of this run, for the link report: same key -> OR of its failing types
        self.run_failures = {}
        self.aborted = {}  # device_id -> a source that stopped on a barrier timeout (_log_abort)
        self.flag_seq = 0  # pcie_mcast: the last 4-byte flag value the host multicast
        self.l1_ecc_halt_addr = None  # where tt-metal's L1 ECC halt record is on a Tensix core (_l1_ecc_halt_addr)
        self.blackhole_galaxy = ttnn.get_arch_name() == "blackhole" and ttnn.distributed.get_num_devices() == 32
        self._plan()
        # A launch's worst case: every destination of its largest batch timing out once per pattern pass
        largest = max((w.size for windows in self.windows for w in windows), default=MAX_DESTS)
        self.wait_s = float(
            os.environ.get("NOC_TEST_WAIT_S") or largest * self.p["iterations"] * self.p["timeout_ms"] / 1000 + 30
        )
        try:  # names a device by /dev/tenstorrent index too, the name UMD and tt-smi use
            from tt_py_test_utils_common.aiclk_control import metal_id_to_pci_index

            self.pci_of = metal_id_to_pci_index()
        except Exception as e:
            logger.warning(f"NOC integrity: no /dev/tenstorrent index per device: {e!r}")
            self.pci_of = {}
        self._init_nd_state()  # OpTestBase.chip_locations() needs its state before run_op_test
        self.chip_names = {}

    def _chip(self, device_id):
        """'chip <id> (UBB<tray> ASIC<n> /dev/tenstorrent/<N> <BDF>)': where it is, from OpTestBase's chip map."""
        if device_id not in self.chip_names:
            where = self.chip_locations().get(device_id, "").split(" board=")[0]
            if not where:
                where = "pci " + str(self.pci_of.get(device_id, "?"))
            self.chip_names[device_id] = f"chip {device_id} ({where})"
        return self.chip_names[device_id]

    # ---------------------------------------------------------------- plan
    def _coords(self):
        # Not list(MeshCoordinateRange(shape)): its Python iterator yields one coordinate object, mutated in place.
        shape = self.mesh_device.shape
        return [ttnn.MeshCoordinate(r, c) for r in range(shape[0]) for c in range(shape[1])]

    def _plan(self):
        md = self.mesh_device
        grid = md.compute_with_storage_grid_size()
        rows = min(self.p["tensix_rows"], grid.y) if self.p["tensix_rows"] else grid.y
        self.grid = grid
        self.eth_risc = ttnn.experimental.ethernet.get_risc_info(md)
        eth_start, eth_end = ttnn.experimental.ethernet.get_l1_range(md)

        tensix_dests = []
        for y in range(rows):
            for x in range(grid.x):
                v = md.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                tensix_dests.append(
                    Dest("tensix", v.x, v.y, f"tensix [logical {x}-{y}, virtual {v.x}-{v.y}]", logical=(x, y))
                )
        num_banks = md.dram_grid_size().x
        dram_dests = [Dest("dram", DEST_DRAM_BANK, b, f"dram bank {b}") for b in range(num_banks)]
        virt = {
            (x, y): md.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for y in range(rows) for x in range(grid.x)
        }

        # The tensix case keeps its corners of the whole grid; tensix_all takes the corners of the rows under test
        corner_rows = rows if self.sources_kind in ("tensix_all", "every_tensix") else grid.y
        corners = sorted(
            {(0, 0), (grid.x - 1, 0), (0, corner_rows - 1), (grid.x - 1, corner_rows - 1)}, key=lambda c: (c[1], c[0])
        )

        # Per chip: Ethernet cores differ (active/idle, which channels exist), Tensix and DRAM do not.
        self.chips = {}
        for coord in self._coords():
            device_id = md.get_device_id(coord)
            eth = ttnn.experimental.ethernet.get_cores(md, coord)
            sources = []
            if self.sources_kind in ("eth", "eth_mcast"):
                sources += [
                    Source("eth", e["logical"], e["virtual"], e["active"], e["channel"])
                    for e in eth
                    if self.eth_channels is None or e["channel"] in self.eth_channels
                ]
            if self.sources_kind == "pcie_mcast":  # the host, writing through the chip's PCIe tile
                sources.append(Source("pcie", ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)))
            if self.sources_kind == "corners":
                for x, y in corners:
                    sources.append(
                        Source("tensix", ttnn.CoreCoord(x, y), md.worker_core_from_logical_core(ttnn.CoreCoord(x, y)))
                    )
            if self.sources_kind in ("tensix_all", "every_tensix"):
                # Every Tensix core in the rows under test sends to every Ethernet core; the corners of those rows
                # send to every other destination too, which tells a source-side fault from a destination-side one.
                # every_tensix (NOC_TEST_EVERY_TENSIX): every one of them sends to every destination.
                for y in range(rows):
                    for x in range(grid.x):
                        logical = ttnn.CoreCoord(x, y)
                        sources.append(
                            Source(
                                "tensix",
                                logical,
                                md.worker_core_from_logical_core(logical),
                                eth_dests_only=self.sources_kind == "tensix_all" and (x, y) not in corners,
                            )
                        )
            if self.sources_kind == "mcast":  # every Tensix core in the rows under test sends; the corners fan out too
                sources += [
                    Source("tensix", ttnn.CoreCoord(x, y), virt[(x, y)]) for y in range(rows) for x in range(grid.x)
                ]
            eth_dests = (
                []
                if self.pcie_mcast
                else [
                    Dest(
                        "eth",
                        e["virtual"].x,
                        e["virtual"].y,
                        f"eth ch {e['channel']} [{'active' if e['active'] else 'idle'}]",
                        channel=e["channel"],
                    )
                    for e in eth
                    if not self.mcast  # only Tensix cores receive a multicast
                ]
            )
            self.chips[device_id] = {"coord": coord, "sources": sources, "eth_dests": eth_dests}

        max_sources = max(len(c["sources"]) for c in self.chips.values())
        for chip in self.chips.values():  # room for a slot per source, before any waves
            if self.pcie_mcast:
                chip["extra"], chip["golden"] = [], []
                entries = self._pcie_mcast_entries(grid, rows, virt)
                chip["sources"][0].mcast = [entries if noc in self.pcie_nocs else [] for noc in (0, 1)]
                continue
            if self.mcast:
                chip["extra"], chip["golden"] = [], []
                for i, s in enumerate(chip["sources"]):
                    if s.kind == "eth":  # its own slot in every Tensix core: one Ethernet sender per launch
                        s.mcast = [self._eth_mcast_entries(grid, rows, noc, virt, i) for noc in (0, 1)]
                    else:
                        s.mcast = [self._mcast_entries(grid, rows, s, noc, virt) for noc in (0, 1)]
                continue
            chip["extra"], chip["golden"] = self._extra_dests(chip["coord"], max_sources * self.p["slice_size"])
        if self.mcast or self.pcie_mcast:
            self.max_dests = max(len(e) for c in self.chips.values() for s in c["sources"] for e in s.mcast)
        else:
            self.max_dests = (
                len(tensix_dests)
                + len(dram_dests)
                + max(len(c["eth_dests"]) + len(c["extra"]) for c in self.chips.values())
            )
        # Kernel launches per NOC: batches of MAX_DESTS destinations; tensix_mcast's are its schedule (_mcast_windows)
        self.windows = [
            (
                []  # pcie_mcast launches nothing
                if self.pcie_mcast
                else self._mcast_windows(grid, rows, noc)
                if self.mcast
                else [Window(b * MAX_DESTS, MAX_DESTS, None, "") for b in range(math.ceil(self.max_dests / MAX_DESTS))]
            )
            for noc in (0, 1)
        ]
        self.num_batches = len(self.windows[0])
        slice_size = self.p["slice_size"]
        self.slot_bytes = slice_size + (MCAST_SYNC_BYTES if self.mcast_sync else 0)  # a slot's flag and counter
        # The multicast cases run each launch's NOC0 and NOC1 kernels at once, as the 2D matmul multicasts on both: the
        # no-shared-router rule is per NOC. Each NOC then has its own progress block, buffers and slots.
        self.nocs_together = (
            self.mcast
            and env_int("NOC_TEST_NOCS_TOGETHER", 1) == 1
            and len(self.windows[0]) == len(self.windows[1])
            # an Ethernet core takes both NOCs at once only on two RISCs (single-ERISC mode: one, on NOC1)
            and all(
                self._eth_risc_noc(s.active, 0)[0] != self._eth_risc_noc(s.active, 1)[0]
                for c in self.chips.values()
                for s in c["sources"]
                if s.kind == "eth"
            )
        )
        nocs = 2 if self.nocs_together else 1

        # Each source owns a slot in every destination. When they do not all fit in Ethernet L1 (the smallest
        # destination region), sources run in waves that reuse the slots.
        if self.pcie_mcast:  # one slot: the host multicasts on one NOC at a time
            self.role_slots, self.num_slots, self.num_waves = 1, 1, 1
            for chip in self.chips.values():
                chip["sources"][0].slot, chip["sources"][0].wave = 0, 0
        elif self.mcast:  # destination slots by role (MCAST_ROLE_SLOTS), per NOC; s.slot only seeds its patterns
            self.role_slots = max_sources if self.sources_kind == "eth_mcast" else MCAST_ROLE_SLOTS
            self.num_slots, self.num_waves = self.role_slots * nocs, 1
            for chip in self.chips.values():
                for i, s in enumerate(chip["sources"]):
                    s.slot, s.wave = i, 0
        else:
            capacity = (eth_end - core_layout(eth_start, self.max_dests, slice_size, 0)["dest"]) // slice_size
            assert (
                capacity > 0
            ), f"NOC_TEST_SLICE_SIZE {slice_size} leaves no room for a destination slot in Ethernet L1"
            self.num_slots = min(max_sources, capacity)
            self.num_waves = math.ceil(max_sources / self.num_slots)
            for chip in self.chips.values():
                for i, s in enumerate(chip["sources"]):
                    s.slot, s.wave = i % self.num_slots, i // self.num_slots

        # Ethernet L1 has no allocator: use the free range every Ethernet core leaves to kernels. No Ethernet core
        # receives a multicast, so it has no slots in the multicast cases.
        self.eth_layout = core_layout(
            eth_start, self.max_dests, slice_size, 0 if self.mcast else self.num_slots, self.slot_bytes, nocs
        )
        assert self.eth_layout["end"] <= eth_end, (
            f"Ethernet L1 layout needs {self.eth_layout['end'] - eth_start} B, only {eth_end - eth_start} B free; "
            "lower NOC_TEST_SLICE_SIZE"
        )
        # Tensix L1 and DRAM come from the allocator, through tensors that stay alive for the whole test.
        tensix_bytes = core_layout(0, self.max_dests, slice_size, self.num_slots, self.slot_bytes, nocs)["end"]
        grid_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        shard_rows = align(tensix_bytes) // ALIGN
        l1_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid_set, [shard_rows, ALIGN // 4], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.tensix_tensor = self._zeros([grid.x * grid.y * shard_rows, ALIGN // 4], l1_config)
        self.tensix_layout = core_layout(
            self.tensix_tensor.buffer_address(), self.max_dests, slice_size, self.num_slots, self.slot_bytes, nocs
        )
        dram_rows = num_banks * self.num_slots * slice_size // ALIGN
        self.dram_tensor = self._zeros([dram_rows, ALIGN // 4], ttnn.DRAM_MEMORY_CONFIG)
        dram_base = self.dram_tensor.buffer_address()

        # Destination lists per chip and source: everything but the source itself.
        for chip in self.chips.values():
            for s in chip["sources"]:
                if self.mcast or self.pcie_mcast:  # a group's slot is the same address in every core
                    s.dests, s.extra = [], [[(e, self._mcast_slot(e, noc)) for e in s.mcast[noc]] for noc in (0, 1)]
                    continue
                dests = []
                if not s.eth_dests_only:
                    for d in tensix_dests:
                        if not (s.kind == "tensix" and (d.x, d.y) == (s.virtual.x, s.virtual.y)):
                            dests.append((d, self.tensix_layout["dest"] + s.slot * slice_size))
                for d in chip["eth_dests"]:
                    if not (s.kind == "eth" and (d.x, d.y) == (s.virtual.x, s.virtual.y)):
                        dests.append((d, self.eth_layout["dest"] + s.slot * slice_size))
                if not s.eth_dests_only:
                    for d in dram_dests:
                        dests.append((d, dram_base + s.slot * slice_size))
                s.dests = dests
                for d, nocs, base, per_slot in [] if s.eth_dests_only else chip["extra"]:
                    addr = (dram_base if base is None else base) + (s.slot * slice_size if per_slot else 0)
                    for noc in (0, 1):
                        if nocs[noc]:
                            s.extra[noc].append((d, addr))

        first = next(iter(self.chips.values()))["sources"]
        n_eth = sum(1 for s in first if s.kind == "eth")
        types = f"transaction types: {txns_str(self.txn_mask, self.txn_mask, self.p['packet_size'])}"
        if self.pcie_mcast:
            logger.info(
                f"NOC integrity: case {self.case}, the host multicasts through each chip's PCIe tile (as firmware load "
                f"does) to the Tensix grid, its first and last row and column ({self.max_dests} cores read back per "
                f"chip), each pattern as a {slice_size} B slice and a 4-byte flag, NOC "
                f"{', '.join(map(str, self.pcie_nocs))}, {self.p['iterations']} pattern pass(es) per core"
            )
        elif self.sources_kind == "eth_mcast":
            logger.info(
                f"NOC integrity: case {self.case}, every Ethernet core ({len(first)} per chip) multicasts to the whole "
                f"Tensix grid ({self.max_dests} cores read back per source and NOC), one Ethernet core at a time per "
                f"chip so no two multicasts of a launch pass through one router of a NOC; per pass "
                f"{len(self.windows[0])} launches on NOC0 and {len(self.windows[1])} on NOC1"
                + (", both NOCs at once" if self.nocs_together else "")
                + f"; slice {slice_size} B, packets {self.p['packet_size']} and {SMALL_PACKET} B, burst "
                f"{self.p['burst']}, {types}, {self.p['iterations']} pattern pass(es) per pair"
            )
        elif self.mcast:
            fans = len({c for w in self.windows[0] if w.senders and not w.label.startswith("hops") for c in w.senders})
            hop_counts = [sum(1 for w in ws if w.label.startswith("hops")) for ws in self.windows]
            logger.info(
                f"NOC integrity: case {self.case}, every Tensix core ({len(first)} per chip) multicasts a hop chain to "
                f"its next core in each NOC's direction, and {fans} corners fan out to the grid, their own row and "
                f"column and the opposite ones; up to {self.max_dests} cores read back per source and NOC, "
                f"{self.num_slots} slots; per pass {len(self.windows[0])} launches on NOC0 and "
                f"{len(self.windows[1])} on NOC1"
                + (", both NOCs at once" if self.nocs_together else "")
                + f": the hop chains in {hop_counts[0]} and {hop_counts[1]} whose senders share no router, then each "
                f"corner alone, so no two multicasts of a launch pass through one router of a NOC; "
                f"slice {slice_size} B, "
                f"packets {self.p['packet_size']} and {SMALL_PACKET} B, burst {self.p['burst']}, {types}, "
                f"{self.p['iterations']} pattern pass(es) per pair"
            )
        else:
            logger.info(
                f"NOC integrity: case {self.case}, sources {self.sources_kind} ({n_eth} Ethernet + "
                f"{len(first) - n_eth} Tensix per chip, {sum(1 for s in first if s.eth_dests_only)} of them to "
                f"Ethernet cores only), up to {self.max_dests} destinations each ({len(tensix_dests)} Tensix, "
                f"{len(dram_dests)} DRAM banks, Ethernet), {self.num_slots} slots, {self.num_waves} wave(s) x "
                f"{self.num_batches} batch(es) x 2 NOCs per pass, slice {slice_size} B, packets "
                f"{self.p['packet_size']} and {SMALL_PACKET} B, burst {self.p['burst']}, {types}, "
                f"{self.p['iterations']} pattern pass(es) per pair"
            )
        # programs[noc][wave][batch]: None where no source of the wave has a destination in that batch. Both NOCs at
        # once: programs[0] holds each launch's kernels for both NOCs, and programs[1] stays empty.
        self.programs = [
            [
                [
                    self._mesh_program(self._launch_nocs(noc), wave, batch) if noc in self._pass_nocs() else None
                    for batch in range(len(self.windows[noc]))
                ]
                for wave in range(self.num_waves)
            ]
            for noc in (0, 1)
        ]

    def _mcast_entries(self, grid, rows, s, noc, virt):
        """The cores source s reads back after its multicasts on noc (tensix_mcast), group by group: a hop chain to its
        next core in each of the NOC's directions, then, from a corner, its fan-out to the grid, its own row and column
        (it is inside: its own slot, and a core next to the row or column that must keep its poison) and the opposite
        row and column (outside); noc_mcast_schedule.py defines both. virt: logical -> virtual."""
        lx, ly, gx = s.logical.x, s.logical.y, grid.x
        entries = []

        def group(shape, cores, leak, slot):
            inside = (lx, ly) in cores
            lo = virt[(min(x for x, _ in cores), min(y for _, y in cores))]
            hi = virt[(max(x for x, _ in cores), max(y for _, y in cores))]
            assert all(lo.x <= virt[c].x <= hi.x and lo.y <= virt[c].y <= hi.y for c in cores), "not a rectangle"
            members = [(c, shape, 0) for c in sorted(cores, key=lambda c: (c[1], c[0])) if c != (lx, ly)]
            members += [((lx, ly), f"{shape} self", MCAST_SELF)] if inside else []
            members += [(leak, f"{shape} leak", MCAST_LEAK)] if leak is not None else []
            rect, acks, flags = (lo.x, lo.y, hi.x, hi.y), len(cores) - inside, MCAST_INSIDE if inside else 0
            for k, (c, name, role) in enumerate(members):
                v = virt[c]
                label = f"tensix [logical {c[0]}-{c[1]}, virtual {v.x}-{v.y}]"
                first = MCAST_FIRST if k == 0 else 0
                entries.append(McastEntry(v.x, v.y, label, rect, acks, flags | role | first, name, slot))

        # Slots by role, not by sender: a core receives one hop from each direction and each corner's fan-out
        for k, (shape, c) in enumerate(hop_targets(lx, ly, gx, rows, noc)):
            group(shape, {c}, None, k)
        corner = corners(gx, rows).index((lx, ly)) if (lx, ly) in corners(gx, rows) else 0
        for shape, cores, leak in fanout_groups(lx, ly, gx, rows):
            group(shape, cores, leak, 2 + corner)
        return entries

    def _pcie_mcast_entries(self, grid, rows, virt):
        """The cores the host reads back after its multicasts through the PCIe tile (pcie_mcast): the grid of the rows
        under test, then its first and last row and its first and last column, each of those with the core next to it
        that must keep its poison. e.lrect is the logical rectangle the host multicasts to. virt: logical -> virtual."""
        gx = grid.x
        groups = [("grid", (0, 0, gx - 1, rows - 1), None)]
        for shape, rect, leak in (
            ("first row", (0, 0, gx - 1, 0), (0, 1) if rows > 1 else None),
            ("last row", (0, rows - 1, gx - 1, rows - 1), (0, rows - 2) if rows > 1 else None),
            ("first column", (0, 0, 0, rows - 1), (1, 0) if gx > 1 else None),
            ("last column", (gx - 1, 0, gx - 1, rows - 1), (gx - 2, 0) if gx > 1 else None),
        ):
            if rect not in [r for _, r, _ in groups]:
                groups.append((shape, rect, leak))
        entries = []
        for shape, (x0, y0, x1, y1), leak in groups:
            cores = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
            lo, hi = virt[(x0, y0)], virt[(x1, y1)]
            members = [(c, shape, 0) for c in cores] + ([(leak, f"{shape} leak", MCAST_LEAK)] if leak else [])
            for k, (c, name, role) in enumerate(members):
                v = virt[c]
                label = f"tensix [logical {c[0]}-{c[1]}, virtual {v.x}-{v.y}]"
                flags = role | (MCAST_FIRST if k == 0 else 0)
                e = McastEntry(v.x, v.y, label, (lo.x, lo.y, hi.x, hi.y), len(cores), flags, name, 0)
                e.lrect, e.logical = (x0, y0, x1, y1), c
                entries.append(e)
        return entries

    def _run_pcie_mcast(self):
        """One pass of pcie_mcast. Per NOC, chip and group, each pattern goes out from the host through the PCIe tile
        (ExperimentalNocTestHostMulticastWrite: a multicast TLB window, then an L1 barrier) as a slice and as a 4-byte
        flag, after the leak cores are poisoned; every core is then read back over the host's unicast path
        (ttnn.cluster.read_from_core) and compared, one record per core, latched as a kernel's would be."""
        slice_size = self.p["slice_size"]
        words = slice_size // 4
        poison = np.full(words + 4, MCAST_POISON, dtype=np.uint32)
        write = ttnn._ttnn.device.ExperimentalNocTestHostMulticastWrite
        for noc in self.pcie_nocs:
            for device_id, chip in self.chips.items():
                dests = chip["sources"][0].noc_dests(noc)
                records = [[STATUS_DONE] + [0] * (RESULT_WORDS - 1) for _ in dests]
                inject = self.inject_txn == PCIE_TXN and self.inject_chip in (-1, device_id)
                g = 0
                while g < len(dests):
                    end = g + 1
                    while end < len(dests) and not dests[end][0].flags & MCAST_FIRST:
                        end += 1
                    first, addr = dests[g]
                    x0, y0, x1, y1 = first.lrect
                    start, stop = ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)
                    for it in range(self.p["iterations"]):
                        for pattern in range(len(PATTERNS) - 1):
                            seed = (
                                0x9E3779B9 ^ (device_id << 24) ^ (g << 12) ^ (it << 8) ^ (noc << 4) ^ pattern
                            ) & 0xFFFFFFFF
                            data = host_pattern(pattern, it, addr, words, seed)
                            self.flag_seq = (self.flag_seq + 1) & 0xFFFFFFFF
                            for d, a in dests[g:end]:
                                if d.flags & MCAST_LEAK:
                                    ttnn.cluster.write_to_core(device_id, d.x, d.y, a, poison.tobytes())
                            write(self.mesh_device, chip["coord"], start, stop, addr, data.tolist(), noc)
                            write(self.mesh_device, chip["coord"], start, stop, addr + slice_size, [self.flag_seq], noc)
                            for k in range(g, end):
                                d, a = dests[k]
                                got = np.frombuffer(
                                    ttnn.cluster.read_from_core(device_id, d.x, d.y, a, slice_size + 16),
                                    dtype=np.uint32,
                                ).copy()
                                if (
                                    inject
                                    and self.inject_xy[0] in (INJECT_ANY, d.x)
                                    and self.inject_xy[1] in (INJECT_ANY, d.y)
                                ):
                                    got[0] ^= 1  # test-only fault, in the data and in the flag
                                    got[words] ^= 1
                                leak = d.flags & MCAST_LEAK
                                want = np.append(
                                    poison[:words] if leak else data, MCAST_POISON if leak else self.flag_seq
                                )
                                bad = np.flatnonzero(got[: words + 1] != want.astype(np.uint32))
                                r = records[k]
                                if len(bad) and r[1] == 0:
                                    j = int(bad[0])
                                    r[2:7] = [j * 4, int(want[j]), int(got[j]), pattern, it]
                                    r[8] = PCIE_TXN
                                if len(bad):
                                    r[1] += len(bad)
                                    r[9] |= 1 << PCIE_TXN
                                r[7] += 1
                    g = end
                for k, record in enumerate(records):
                    key = (device_id, 0, noc, k)
                    kept = self.latched.get(key)
                    if kept is None or is_clean(kept):
                        self.latched[key] = record

    def _eth_mcast_entries(self, grid, rows, noc, virt, slot):
        """The cores an Ethernet sender reads back after its multicasts on noc (eth_mcast): the whole Tensix grid of the
        rows under test, from its Ethernet tile (down its own column, then along every row), in its own slot. Never
        inside the rectangle: no self entry, an ack from every core, no loopback types. With fewer rows than the grid,
        the first core of the next row must keep its poison. virt: logical -> virtual."""
        cores = sorted(((x, y) for y in range(rows) for x in range(grid.x)), key=lambda c: (c[1], c[0]))
        lo, hi = virt[cores[0]], virt[cores[-1]]
        rect = (lo.x, lo.y, hi.x, hi.y)
        members = [(c, "grid", 0) for c in cores]
        if rows < grid.y:
            members.append(((0, rows), "grid leak", MCAST_LEAK))
        entries = []
        for k, (c, shape, role) in enumerate(members):
            v = virt[c] if c in virt else self.mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*c))
            label = f"tensix [logical {c[0]}-{c[1]}, virtual {v.x}-{v.y}]"
            flags = role | (MCAST_FIRST if k == 0 else 0)
            entries.append(McastEntry(v.x, v.y, label, rect, len(cores), flags, shape, slot))
        return entries

    def _mcast_slot(self, e, noc):
        """Where multicast entry e's group lands on noc: its role slot, among that NOC's slots when both NOCs run
        at once."""
        return (
            self.tensix_layout["dest"]
            + (e.slot + (noc * self.role_slots if self.nocs_together else 0)) * self.slot_bytes
        )

    def _pass_nocs(self):
        """The NOCs whose launches start a pass's loop: NOC0 alone when both NOCs run at once."""
        return (0,) if self.nocs_together else (0, 1)

    def _launch_nocs(self, noc):
        return (0, 1) if self.nocs_together else (noc,)

    @staticmethod
    def _sender_key(s):
        """How a launch window names a sender: logical (x, y) for Tensix, ("eth", channel) for Ethernet (an Ethernet
        core's logical coordinate, (0, channel), would collide with a Tensix core's)."""
        return (s.logical.x, s.logical.y) if s.kind == "tensix" else ("eth", s.channel)

    def _mcast_windows(self, grid, rows, noc):
        """The multicast cases' launches on noc. eth_mcast: each Ethernet sender alone per chip, its whole list in one
        launch (its grid multicast crosses every router). tensix_mcast: noc_mcast_schedule.mcast_windows; every source's
        entries are its hops first, as many for every core, then a corner's fan-out, so each launch reads the same
        offset of every sender's list."""
        if self.sources_kind == "eth_mcast":
            n = max(len(s.mcast[noc]) for c in self.chips.values() for s in c["sources"])
            assert n <= MCAST_ETH_MAX_DESTS, f"an Ethernet sender reads {n} cores back, more than {MCAST_ETH_MAX_DESTS}"
            keys = sorted({self._sender_key(s) for c in self.chips.values() for s in c["sources"]}, key=lambda k: k[1])
            return [Window(0, n, frozenset([k]), f"eth ch {k[1]}") for k in keys]
        hops = len(hop_targets(0, 0, grid.x, rows, noc))
        fanout = {}
        for chip in self.chips.values():
            for s in chip["sources"]:
                is_hop = [e.shape.startswith("hop ") for e in s.mcast[noc]]
                assert is_hop == [True] * hops + [False] * (len(is_hop) - hops), f"{s}: not its hops first"
                if len(is_hop) > hops:
                    n = fanout.setdefault((s.logical.x, s.logical.y), len(is_hop) - hops)
                    assert n == len(is_hop) - hops, f"{s}: its fan-out differs between chips"
        return mcast_windows(grid.x, rows, noc, fanout, MAX_DESTS)

    def _extra_dests(self, coord, region_bytes):
        """What NOC_TEST_DRAM_ALL_NIUS / _PCIE / _ARC / _X280 add for the chip at coord, as (Dest, targeted per NOC,
        base address or None for the DRAM buffer, one slot per source), and ARC's golden words. region_bytes: the room
        each host memory or X280 destination needs."""
        p = self.p
        extra, golden = [], []
        for e in ttnn._ttnn.device.ExperimentalGetNocTestEndpoints(
            self.mesh_device,
            coord,
            dram=bool(p["dram_all_nius"]),
            pcie=p["pcie"],
            arc=p["arc"],
            l2cpu=p["x280"],
            region_bytes=region_bytes,
            packet_bytes=p["packet_size"],
        ):
            (x, y), (x0, y0) = e["xy"], e["noc0"]
            if e["kind"] == "dram":  # the bank address is the same through every NIU of a channel
                d = Dest("dram", x, y, f"dram ch {e['index']} niu {e['subchannel']} [noc0 {x0}-{y0}]")
                extra.append((d, e["nocs"], None, True))
            elif e["kind"] == "pcie":
                extra.append((Dest("pcie", DEST_PCIE, 0, f"pcie [noc0 {x0}-{y0}]"), e["nocs"], e["address"], True))
            elif e["kind"] == "arc":
                d = Dest("arc", x | DEST_READ_ONLY, y, f"arc [noc0 {x0}-{y0}] (read-only)")
                extra.append((d, e["nocs"], e["address"], False))
                golden = list(e["expected"])
            else:
                d = Dest("x280", x | DEST_UNLINKED, y, f"x280 {e['index']} [noc0 {x0}-{y0}]")
                extra.append((d, e["nocs"], e["address"], True))
        return extra, golden

    def _zeros(self, shape, memory_config):
        return ttnn.from_torch(
            torch.zeros(shape, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            memory_config=memory_config,
            mesh_mapper=self.from_torch_mesh_mapper,
        )

    def _compile_args(self, layout, noc, batch, device_id):
        results = layout["results"] + (noc * self.max_dests + self.windows[noc][batch].offset) * RESULT_WORDS * 4
        p = self.p
        inject = self.inject_txn != INJECT_ANY and self.inject_chip in (-1, device_id)
        return [
            layout["progress"][noc],
            results,
            layout["src"][noc],
            layout["readback"][noc],
            p["slice_size"],
            p["iterations"],
            p["timeout_ms"],
            p["packet_size"],
            p["burst"],
            self.txn_mask,
            self.inject_txn if inject else INJECT_ANY,
            *self.inject_xy,
            1 if self.mcast else 0,
            self.mcast_sync,
        ]

    def _eth_risc_noc(self, active, noc):
        """(processor, NOC) of an Ethernet kernel in pass noc, as the deployment Ethernet tests pick them
        (set_arch_specific_eth_config). The second processor only where the core's mode has two RISCs; an active core
        whose firmware keeps one RISC for itself runs both passes on NOC1."""
        info = self.eth_risc
        riscs = info["active_eth_riscs"] if active else info["idle_eth_riscs"]
        processor = noc if riscs > 1 else 0
        kernel_noc = noc
        if active and not info["active_fw_cooperative"]:
            kernel_noc = processor if info["active_eth_riscs"] > 1 else 1
        return processor, kernel_noc

    def _kernel_noc(self, s, noc):
        """The NOC source s's kernel uses in pass noc."""
        return self._eth_risc_noc(s.active, noc)[1] if s.kind == "eth" else noc

    def _noc_label(self, s, noc):
        """A pair's "noc <pass>", plus the NOC its kernel used where that is the other one."""
        kernel_noc = self._kernel_noc(s, noc)
        return f"noc {noc}" + (f" (runs on NOC{kernel_noc})" if kernel_noc != noc else "")

    def _eth_config(self, active, noc):
        """Processor and NOC for an Ethernet kernel (_eth_risc_noc)."""
        processor, kernel_noc = self._eth_risc_noc(active, noc)
        eth = ttnn.experimental.ethernet
        return eth.EthernetConfigDescriptor(
            eth_mode=eth.EthernetKernelMode.SENDER if active else eth.EthernetKernelMode.IDLE,
            noc=ttnn.NOC.RISCV_1_default if kernel_noc else ttnn.NOC.RISCV_0_default,
            processor=ttnn.DataMovementProcessor.RISCV_1 if processor else ttnn.DataMovementProcessor.RISCV_0,
        )

    def _batch_sources(self, chip, noc, wave, batch):
        """(source, its destination count in this batch) for the sources of a wave with work in this batch: the
        batch's window of their destinations, for the senders it names (all where it names none)."""
        w = self.windows[noc][batch]
        return [
            (s, n)
            for s in chip["sources"]
            if s.wave == wave
            and (w.senders is None or self._sender_key(s) in w.senders)
            and (n := len(self._batch_dests(s, noc, batch)))
        ]

    def _batch_dests(self, s, noc, batch):
        w = self.windows[noc][batch]
        return s.noc_dests(noc)[w.offset : w.offset + w.size]

    def _batch_str(self, noc, batch):
        """The batch as "batch <b>/<n>", and the launch's name where it has one (tensix_mcast: "hops 2 of 5")."""
        label = self.windows[noc][batch].label
        return f"batch {batch + 1}/{len(self.windows[noc])}" + (f" ({label})" if label else "")

    def _mesh_program(self, nocs, wave, batch):
        """One launch: each chip's kernels for batch of wave on nocs (both NOCs at once: a kernel per NOC on each
        core, on that NOC's processor)."""
        mesh_program = ttnn.MeshProgramDescriptor()
        empty = True
        for device_id, chip in self.chips.items():
            groups = {}  # one kernel per (NOC, core kind, active) group
            for noc in nocs:
                for s, _ in self._batch_sources(chip, noc, wave, batch):
                    groups.setdefault((noc, s.kind, s.active), []).append(s)
            if not groups:
                continue
            empty = False
            kernels = []
            for (noc, kind, active), sources in groups.items():
                rt_args = ttnn.RuntimeArgs()
                for s in sources:
                    batch_dests = self._batch_dests(s, noc, batch)
                    seed = (0x9E3779B9 ^ (device_id << 24) ^ (s.slot << 8) ^ noc) & 0xFFFFFFFF
                    args = [seed, len(batch_dests)]
                    for d, addr in batch_dests:
                        args += d.words(addr) if d.kind == "mcast" else [d.x, d.y, addr]
                    args += chip["golden"]  # what a read-only destination must return
                    rt_args[s.logical.x][s.logical.y] = args
                layout = self.eth_layout if kind == "eth" else self.tensix_layout
                config = (
                    self._eth_config(active, noc)
                    if kind == "eth"
                    else ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1 if noc else ttnn.DataMovementProcessor.RISCV_0,
                        noc=ttnn.NOC.RISCV_1_default if noc else ttnn.NOC.RISCV_0_default,
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=KERNEL,
                        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(s.logical, s.logical) for s in sources]),
                        compile_time_args=self._compile_args(layout, noc, batch, device_id),
                        runtime_args=rt_args,
                        config=config,
                    )
                )
            program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])
            mesh_program[ttnn.MeshCoordinateRange(chip["coord"], chip["coord"])] = program
        return None if empty else mesh_program

    # ---------------------------------------------------------------- OpTestBase hooks
    def _clear_results(self):
        """Overwrite every source's result records, so stale ones from an earlier pass cannot look like a pass."""
        for device_idx in self.device_ids:
            ttnn.device.synchronize_device(self.get_device(device_idx))
        # Only the records each source uses, per NOC: a tensix_all source to Ethernet cores only has a few of them
        for chip in self.chips.values():
            for s in chip["sources"]:
                if s.kind == "pcie":  # the host keeps its records itself
                    continue
                for noc in (0, 1):
                    stale = [STATUS_STALE] * (len(s.noc_dests(noc)) * RESULT_WORDS)
                    ttnn.experimental.reload.write_core_l1(
                        self.mesh_device,
                        s.logical,
                        self._layout(s)["results"] + noc * self.max_dests * RESULT_WORDS * 4,
                        stale,
                        chip["coord"],
                        core_type=self._core_type(s),
                    )

    def run_device_operation(self):
        self._clear_results()
        if os.environ.get("NOC_TEST_DRY_RUN") == "1":  # self-check: launch nothing, every pair must fail
            return None
        self.passes += 1
        if self.pcie_mcast:
            self._run_pcie_mcast()
            return None
        for noc in self._pass_nocs():
            nocs = self._launch_nocs(noc)
            for wave in range(self.num_waves):
                for batch in range(len(self.windows[noc])):
                    if self.programs[noc][wave][batch] is None:
                        continue
                    logger.debug(
                        f"NOC integrity: launch pass {self.passes} noc {'+'.join(map(str, nocs))} wave {wave} "
                        f"batch {batch}"
                    )
                    self._launch(nocs, wave, batch)
                    for n in nocs:
                        self._wait_launch(n, wave, batch)
        return None

    def _launch(self, nocs, wave, batch):
        """generic_op under a watchdog. In slow dispatch the launch goes chip by chip and waits for each chip to take
        it, so a chip whose earlier kernels never finished blocks it forever, inside C++, before any per-chip wait of
        ours runs. If the launch has not returned after the wait limit, the watchdog names the first chip whose sources
        never started this launch, logs it as wedged (the lines the didt runner reads as a HANG on that chip) and exits
        (_exit_wedged). generic_op releases the GIL, so the watchdog thread runs while it blocks."""
        done = threading.Event()

        def watch():
            if done.wait(self.wait_s):
                return
            where = self._where(nocs, wave, batch)
            # A chip with a source that aborted on a timeout earlier is what blocks the launch: name it first
            stuck = next((d for d in self.device_ids if d in self.aborted), None)
            unreadable = False
            for device_id in [] if stuck is not None else self.device_ids:
                chip = self.chips[device_id]
                try:
                    for noc in nocs:
                        offset = (noc * self.max_dests + self.windows[noc][batch].offset) * RESULT_WORDS * 4
                        for s, n in self._batch_sources(chip, noc, wave, batch)[:1]:
                            if self._read_l1(chip, s, self._layout(s)["results"] + offset, 4)[0] == STATUS_STALE:
                                stuck = device_id
                except Exception:
                    stuck, unreadable = device_id, True  # a read that fails names the chip as well
                if stuck is not None:
                    break
            if stuck is None:
                logger.error(
                    f"NOC integrity: launch {where} did not return after {self.wait_s:g} s; every chip started it"
                )
                stuck = self.device_ids[-1]
            logger.error(
                f"NOC integrity: {self._chip(stuck)} timed out {where}: the launch did not return after "
                f"{self.wait_s:g} s, "
                + (
                    f"after src {self.aborted[stuck]} on this chip stopped on a barrier timeout"
                    if stuck in self.aborted
                    else "and this chip's sources never started it"
                )
            )
            # A Tensix core halted on an L1 ECC error never finishes its kernel, and then blocks the next launch
            halts = {} if unreadable else self._l1_ecc_halts(stuck, self.chips[stuck]["sources"])
            for s, text in halts.items():
                logger.error(f"NOC hang: {self._chip(stuck)} src {s}: its BRISC is {text}")
            logger.error(
                f"NOC FAILURE SUMMARY: wedged chips: {self._chip(stuck)} noc {'+'.join(map(str, nocs))} "
                + (f"wave {wave + 1}/{self.num_waves} " if self.num_waves > 1 else "")
                + f"{self._batch_str(nocs[0], batch)} (pass {self.passes}): the launch never reached it"
                + l1_ecc_halt_note(halts)
            )
            self._exit_wedged(stuck, force=True)

        watchdog = threading.Thread(target=watch, name="noc-launch-watchdog", daemon=True)
        watchdog.start()
        try:
            ttnn.generic_op([self.tensix_tensor, self.dram_tensor], self.programs[nocs[0]][wave][batch])
        finally:
            done.set()

    def _where(self, noc, wave, batch):
        """ "pass <p> NOC<n> batch <b>" (noc: one NOC, or the NOCs of a launch that runs both, "NOC0+1")."""
        nocs = noc if isinstance(noc, tuple) else (noc,)
        waves = f" wave {wave + 1}/{self.num_waves}" if self.num_waves > 1 else ""
        label = self.windows[nocs[0]][batch].label
        return f"pass {self.passes} NOC{'+'.join(map(str, nocs))}{waves} batch {batch}" + (
            f" ({label})" if label else ""
        )

    def _wait_launch(self, noc, wave, batch):
        """Wait for one launch device by device, so a chip that hangs is named (see the module docstring): each
        source's records of this launch are polled until it has finished: none still STATUS_STALE (not started) and
        none not run (the kernel marks each record not run first, then done or timed out), or a barrier timeout (the
        kernel then aborts, leaving its later records not run). The finished records are latched (_latch)."""
        where = self._where(noc, wave, batch)
        offset = (noc * self.max_dests + self.windows[noc][batch].offset) * RESULT_WORDS * 4
        for device_id in self.device_ids:
            chip = self.chips[device_id]
            pending = self._batch_sources(chip, noc, wave, batch)
            logger.debug(f"NOC integrity: waiting on {self._chip(device_id)} {where}")
            deadline = time.monotonic() + self.wait_s
            started = {}  # source -> whether it has started this launch, from its last read
            reading = None
            try:
                while pending:
                    still = []
                    for s, n in pending:
                        reading = s
                        words = self._read_l1(chip, s, self._layout(s)["results"] + offset, n * RESULT_WORDS * 4)
                        reading = None
                        statuses = [words[k * RESULT_WORDS] for k in range(n)]
                        started[s] = STATUS_STALE not in statuses
                        aborted = any(st in STATUS_TIMEOUTS for st in statuses)
                        if not aborted and any(st in (STATUS_STALE, STATUS_NOT_RUN) for st in statuses):
                            still.append((s, n))
                        else:
                            self._latch(device_id, s, noc, batch, words, n)
                            if aborted:
                                self._log_abort(device_id, s, noc, batch, words, n)
                    pending = still
                    if pending and time.monotonic() > deadline:
                        raise TimeoutError(
                            f"{len(pending)} source(s) not finished after {self.wait_s:g} s, first {pending[0][0]}"
                        )
                    if pending:
                        time.sleep(0.001)
            except Exception as e:
                timed_out = isinstance(e, TimeoutError) or "timeout" in str(e).lower()
                first = (str(e).splitlines() or [repr(e)])[0]
                if reading is not None:
                    first += f" (reading src {reading})"
                logger.error(
                    f"NOC integrity: {self._chip(device_id)} {'timed out' if timed_out else 'failed'} {where}: {first}"
                )
                halts = self._log_stuck_sources(device_id, noc, batch, [s for s, _ in pending], started, reading)
                logger.error(
                    f"NOC FAILURE SUMMARY: wedged chips: {self._chip(device_id)} noc {noc} "
                    + (f"wave {wave + 1}/{self.num_waves} " if self.num_waves > 1 else "")
                    + f"{self._batch_str(noc, batch)} (pass {self.passes}): {len(pending)} source(s) did not "
                    "finish"
                    + (f"; host read of src {reading} failed" if reading is not None else "")
                    + l1_ecc_halt_note(halts)
                )
                self._exit_wedged(device_id)
                raise

    def _exit_wedged(self, device_id, force=False):
        """Exit the process now: the wedged chip's kernels never finish, and closing the mesh (slow dispatch waits for
        every program) would then wait forever, past pytest's timeout, which cannot interrupt it. The lines above name
        the chip; the didt runner reads them as a HANG on it. NOC_TEST_EXIT_ON_HANG=0 re-raises instead."""
        if os.environ.get("NOC_TEST_EXIT_ON_HANG", "1") == "0" and not force:  # a blocked launch cannot re-raise
            return
        self._release_vf_forces()
        logger.error(
            f"NOC integrity: exiting (rc {EXIT_WEDGED}) without closing the mesh: {self._chip(device_id)} is wedged "
            "and closing would wait on it forever; reset the boards before the next run"
        )
        logger.complete()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(EXIT_WEDGED)

    def _release_vf_forces(self):
        """os._exit skips run_op_test's cleanup, so first name the VF sweep point that wedged and release the sweep's
        forced AICLK and VDD (OpTestBase.stop_vf_sweep, after the summary of the points that ran): the chips are then
        left at the firmware's clock and voltage, not at the point under test. At most RELEASE_S: a chip that no longer
        answers must not keep the process from exiting."""
        if self._vf_clock is None:
            return
        if self._sweep_steps:
            step = self._sweep_steps[-1]
            logger.error(
                f"NOC integrity: wedged at VF sweep step {len(self._sweep_steps)}/{len(self.vf_steps)}: AICLK "
                f"{step['mhz']} MHz, VDD +{step['offset']} mV"
            )
        releasing = threading.Thread(target=self.stop_vf_sweep, name="noc-vf-release", daemon=True)
        releasing.start()
        releasing.join(RELEASE_S)
        if releasing.is_alive():
            logger.error(f"NOC integrity: releasing the VF sweep's AICLK and VDD did not finish within {RELEASE_S} s")

    def _log_abort(self, device_id, s, noc, batch, words, n):
        """A source that stopped on a barrier timeout, logged now: its kernel returned, but a NOC transfer it left
        outstanding can keep the core from finishing, and then the next launch never returns (see _launch), so this
        line may be the last word on it. The chip is remembered as the first suspect for a launch that blocks."""
        for k in range(n):
            record = list(words[k * RESULT_WORDS : (k + 1) * RESULT_WORDS])
            if record[0] in STATUS_TIMEOUTS:
                d, addr = s.noc_dests(noc)[self.windows[noc][batch].offset + k]
                logger.error(
                    f"NOC failure: {self._chip(device_id)} src {s} -> dst {d}{d.via} @{addr:#x} "
                    f"{self._noc_label(s, noc)}: {self._describe(record)}"
                )
                self.aborted.setdefault(device_id, str(s))
                return

    def _latch(self, device_id, s, noc, batch, words, n):
        """Keep a launch's records until the next determinism check reads them (read_outputs): a failing record
        is kept over later clean ones, so a pass that is not a check cannot hide a failure."""
        i = self.chips[device_id]["sources"].index(s)
        for k in range(n):
            key = (device_id, i, noc, self.windows[noc][batch].offset + k)
            record = list(words[k * RESULT_WORDS : (k + 1) * RESULT_WORDS])
            kept = self.latched.get(key)
            if kept is None or is_clean(kept):
                self.latched[key] = record

    def _layout(self, s):
        return self.eth_layout if s.kind == "eth" else self.tensix_layout

    @staticmethod
    def _core_type(s):
        return ttnn.CoreType.ETH if s.kind == "eth" else ttnn.CoreType.WORKER

    def _read_l1(self, chip, s, addr, size):
        return ttnn.experimental.reload.read_core_l1(
            self.mesh_device, s.logical, addr, size, chip["coord"], core_type=self._core_type(s)
        )

    def _log_stuck_sources(self, device_id, noc, batch, sources, started, failed_read):
        """One "NOC hang" line per source that did not finish this launch: the destination, pattern, transaction type
        and iteration it was on (its progress words), or that it never started; and for a Tensix source whose BRISC
        tt-metal's L1 ECC handler halted, what its halt record says. Stops at the first read that fails: a wedged NOC
        fails every read of that chip, and each failure costs an MMIO timeout. Returns the halted sources
        (_l1_ecc_halts)."""
        chip = self.chips[device_id]
        halts = {} if failed_read is not None else self._l1_ecc_halts(device_id, sources)
        for s in sources:
            head = f"NOC hang: {self._chip(device_id)} src {s} noc {noc} {self._batch_str(noc, batch)}"
            halted = f"; its BRISC is {halts[s]}" if s in halts else ""
            if s is failed_read:
                logger.error(f"{head}: its host read failed, progress unknown")
                return halts
            if not started.get(s, False):
                logger.error(f"{head}: never started (its results of this launch were never written){halted}")
                continue
            try:
                heartbeat, state, d, pattern, iteration, txn = self._read_l1(
                    chip, s, self._layout(s)["progress"][noc], PROGRESS_WORDS * 4
                )[:6]
            except Exception as e:
                logger.error(f"{head}: progress unreadable: {(str(e).splitlines() or [repr(e)])[0]}")
                return halts
            d_idx = self.windows[noc][batch].offset + d
            dests = s.noc_dests(noc)
            if d < self.windows[noc][batch].size and d_idx < len(dests):
                dest = f"dst {dests[d_idx][0]} @{dests[d_idx][1]:#x}"
            else:
                dest = f"destination {d} of the batch (out of range)"
            logger.error(
                f"{head}: source stopped making progress at {dest} ({PATTERNS[pattern % len(PATTERNS)]}, "
                f"{txn_str(txn % NUM_ANY_TXNS, self.p['packet_size'])}, iteration {iteration}, heartbeat {heartbeat}, "
                f"state {PROGRESS_STATE.get(state, hex(state))}); its later destinations in this batch did not run"
                + halted
            )
        return halts

    def _l1_ecc_halt_addr(self, device_id, stuck):
        """Where tt-metal's L1 ECC halt record is on a Tensix core: the progress word the kernel writes it to, read from
        a Tensix source of this chip that has run (those not in stuck first: they finished this launch), then kept.
        None until one has, and off Blackhole (the word is 0). Tries at most 4 sources and stops at the first read
        that fails."""
        if self.l1_ecc_halt_addr is None:
            chip = self.chips[device_id]
            tensix = [s for s in chip["sources"] if s.kind == "tensix"]
            for s in sorted(tensix, key=lambda s: s in stuck)[:4]:
                try:
                    words = self._read_l1(chip, s, self._layout(s)["progress"][0], PROGRESS_WORDS * 4)
                except Exception:
                    break
                state, addr = words[1], words[PROGRESS_WORDS - 1]
                if state in PROGRESS_STATE and 0 < addr < self.tensix_layout["progress"][0] and addr % 4 == 0:
                    self.l1_ecc_halt_addr = addr
                    break
        return self.l1_ecc_halt_addr

    def _l1_ecc_halts(self, device_id, sources):
        """{source: what its halt record says (l1_ecc_halt_str)} for the Tensix sources among these whose BRISC
        tt-metal's L1 ECC handler halted: an L1 defect, where the core then never finishes a launch. Empty off
        Blackhole and before any Tensix source has run (_l1_ecc_halt_addr). Stops at the first read that fails."""
        tensix = [s for s in sources if s.kind == "tensix"]
        addr = self._l1_ecc_halt_addr(device_id, tensix) if tensix else None
        halts = {}
        for s in tensix if addr else []:
            try:
                text = l1_ecc_halt_str(self._read_l1(self.chips[device_id], s, addr, L1_ECC_HALT_WORDS * 4))
            except Exception:
                break
            if text:
                halts[s] = text
        return halts

    def release_output(self, out):
        pass

    def _unused(self, s, d):
        """A pair on an Ethernet channel a Blackhole Galaxy leaves unused by design: only a warning."""
        return self.blackhole_galaxy and (
            (s.kind == "eth" and s.channel in UNUSED_GALAXY_ETH_CHANNELS)
            or (d.kind == "eth" and d.channel in UNUSED_GALAXY_ETH_CHANNELS)
        )

    def _describe(self, record):
        status, mismatches, first, expected, actual, pattern, iteration, transfers, txn, txn_mask = record
        packet = self.p["packet_size"]
        at = f"{PATTERNS[pattern % len(PATTERNS)]}, {txn_str(txn % NUM_ANY_TXNS, packet)}, iteration {iteration}"
        where = f"+{first:#x}"
        if self.mcast_sync and first == self.p["slice_size"]:
            where = f"the 4-byte flag (+{first:#x})"
        elif self.mcast_sync and first == self.p["slice_size"] + MCAST_COUNTER_OFFSET:
            where = f"the atomic counter (+{first:#x}, {MCAST_ATOMIC_INCS} increments sent)"
        failing = (
            f"; failing transaction types: {txns_str(txn_mask, self.txn_mask, packet)}" if txn_mask & ANY_TXNS else ""
        )
        if status == STATUS_DONE:
            return (
                f"{mismatches} words in {transfers} transfers, first at {where}, expected {expected:#010x}, got "
                f"{actual:#010x} ({at}){failing}"
            )
        if status in STATUS_TIMEOUTS:
            return f"{STATUS[status]} ({at}){failing}"
        return STATUS.get(status, f"status {status}")

    def read_outputs(self, out, pool):
        """Per device: every source's result records of both NOCs since the last check (int64), from what the waits
        latched; a record no launch left (a dry run) is read from L1. Pairs on unused channels are logged as warnings
        and compared as clean, so they can neither fail the check nor differ from the reference."""

        def read_chip(device_id):
            chip = self.chips[device_id]
            words = []
            for i, s in enumerate(chip["sources"]):
                fresh = None
                for noc in (0, 1):
                    for d_idx, (d, addr) in enumerate(s.noc_dests(noc)):
                        record = self.latched.get((device_id, i, noc, d_idx))
                        if record is None:
                            if fresh is None:
                                fresh = self._read_l1(
                                    chip, s, self._layout(s)["results"], 2 * self.max_dests * RESULT_WORDS * 4
                                )
                            o = (noc * self.max_dests + d_idx) * RESULT_WORDS
                            record = list(fresh[o : o + RESULT_WORDS])
                        if self._unused(s, d):
                            if not is_clean(record):
                                logger.warning(
                                    f"NOC {'mismatch' if record[0] == STATUS_DONE else 'failure'}: "
                                    f"{self._chip(device_id)} src {s} -> dst {d} @{addr:#x} {self._noc_label(s, noc)}: "
                                    f"{self._describe(record)} [unused channel]"
                                )
                            record = CLEAN_RECORD
                        words += record
            return torch.tensor(words, dtype=torch.int64)

        outputs = list(pool.map(read_chip, self.device_ids))
        self.latched = {}
        return outputs

    def output_failures(self, outputs):
        bad = []
        logged = 0
        pairs = {}  # (device_id, noc) -> failing (source, destination) pairs, unused channels left out
        for output_id, device_id in enumerate(self.device_ids):
            words = outputs[output_id].tolist()
            failed = False
            o = 0
            for i, s in enumerate(self.chips[device_id]["sources"]):
                for noc in (0, 1):
                    for d_idx, (d, addr) in enumerate(s.noc_dests(noc)):
                        record = words[o : o + RESULT_WORDS]
                        o += RESULT_WORDS
                        if is_clean(record):
                            continue
                        failed = True
                        # a multicast receiver: by which shape, as one tile can receive several of a source's
                        pairs.setdefault((device_id, noc), []).append((str(s), f"{d}{d.via}"))
                        key = (device_id, i, noc, d_idx)
                        self.run_failures[key] = self.run_failures.get(key, 0) | record_types(record)
                        if logged < MAX_LOGGED_FAILURES:
                            logged += 1
                            logger.error(
                                f"NOC {'mismatch' if record[0] == STATUS_DONE else 'failure'}: {self._chip(device_id)} "
                                f"src {s} -> dst {d}{d.via} @{addr:#x} {self._noc_label(s, noc)}: "
                                f"{self._describe(record)}"
                            )
            bad.append(failed)
        if logged >= MAX_LOGGED_FAILURES:
            logger.error(f"NOC integrity: only the first {MAX_LOGGED_FAILURES} failures are listed; see the summary")
        self._log_failure_summary(pairs)
        return bad

    def _log_failure_summary(self, pairs):
        """Failing pairs per chip and NOC, grouped like the old C++ test's NOC FAILURE SUMMARY: a source failing to
        several destinations points at the source's path, a destination failing from several sources at its own path,
        and the rest are isolated pairs."""
        if not pairs:
            return

        def listed(items, indent):
            shown = [f"{indent}{x}" for x in items[:MAX_SUMMARY_ENTRIES]]
            if len(items) > MAX_SUMMARY_ENTRIES:
                shown.append(f"{indent}... and {len(items) - MAX_SUMMARY_ENTRIES} more")
            return shown

        lines = [f"NOC FAILURE SUMMARY (pass {self.passes}):"]
        for (device_id, noc), failing in sorted(pairs.items()):
            by_src, by_dst = {}, {}
            for s, d in failing:
                by_src.setdefault(s, []).append(d)
                by_dst.setdefault(d, []).append(s)
            lines.append(
                f"{self._chip(device_id)} noc {noc}: {len(failing)} failing pair(s), {len(by_src)} source(s), "
                f"{len(by_dst)} destination(s)"
            )
            rec_src = {s: ds for s, ds in by_src.items() if len(ds) > 1}
            rec_dst = {d: ss for d, ss in by_dst.items() if len(ss) > 1}
            if rec_src:
                lines.append("  Recurring sources (one source -> many destinations: suspect the source's path):")
                for s, ds in sorted(rec_src.items(), key=lambda x: -len(x[1])):
                    lines.append(f"    src {s} -> {len(ds)} destinations")
                    lines += listed([f"dst {d}" for d in ds], "        ")
            if rec_dst:
                lines.append(
                    "  Recurring destinations (many sources -> one destination: suspect the destination's path):"
                )
                for d, ss in sorted(rec_dst.items(), key=lambda x: -len(x[1])):
                    lines.append(f"    dst {d} <- {len(ss)} sources")
                    lines += listed([f"src {s}" for s in ss], "        ")
            isolated = [(s, d) for s, d in failing if len(by_src[s]) == 1 and len(by_dst[d]) == 1]
            if isolated:
                lines.append("  Isolated pairs:")
                lines += listed([f"src {s} -> dst {d}" for s, d in isolated], "    ")
        logger.error("\n".join(lines))

    def run_op_test(self):
        try:
            super().run_op_test()
        finally:  # also when the ND verdict fails the test; not after a wedged chip (os._exit)
            self._log_link_report()

    def _log_link_report(self):
        """The "NOC link report" lines of the module docstring: every pair that failed at any check of the run
        (run_failures), counted per chip and NOC its kernel ran on, against every pair that ran there."""
        if not self.run_failures:
            return
        packet = self.p["packet_size"]
        lines = []
        for device_id in self.device_ids:
            per_noc = {}  # kernel NOC -> scope -> [failing pairs, pairs, OR of the failing types]
            for i, s in enumerate(self.chips[device_id]["sources"]):
                for noc in (0, 1):
                    scopes = per_noc.setdefault(self._kernel_noc(s, noc), {})
                    for d_idx, (d, _) in enumerate(s.noc_dests(noc)):
                        if self._unused(s, d):
                            continue
                        types = self.run_failures.get((device_id, i, noc, d_idx))
                        names = ["all", f"dst {dst_kind(d)}", f"src {s.kind}", ("dst", str(d)), ("src", str(s))]
                        if d.kind == "mcast":
                            names.append(f"shape {d.shape}")
                        for scope in names:
                            count = scopes.setdefault(scope, [0, 0, 0])
                            count[1] += 1
                            if types is not None:
                                count[0] += 1
                                count[2] |= types
            for kernel_noc, scopes in sorted(per_noc.items()):
                k_all, n_all, _ = scopes.get("all", (0, 0, 0))
                if not k_all:
                    continue
                head = f"NOC link report: {self._chip(device_id)} NOC{kernel_noc}"
                tail = lambda k, n, types: (
                    f"{k}/{n} pairs fail; types {types:#06x}: {txn_signature(types, self.txn_mask, packet)}"
                )
                kinds = sorted((s for s in scopes if isinstance(s, str) and s != "all"), key=lambda s: (s[0] != "d", s))
                for scope in ["all"] + kinds:
                    k, n, types = scopes[scope]
                    if k:
                        lines.append(f"{head} {scope}: {tail(k, n, types)}")
                if k_all == n_all:
                    continue  # every pair failed: no endpoint stands out
                # Behind two or more failures, most failing first (then the higher share): k/n says whether the tile
                # fails on every pair or on some routes only
                endpoints = sorted(
                    ((s, c) for s, c in scopes.items() if isinstance(s, tuple) and c[0] >= 2),
                    key=lambda e: (-e[1][0], e[1][1], e[0][0] != "dst", e[0][1]),
                )
                for (side, label), (k, n, types) in endpoints[:MAX_SUMMARY_ENTRIES]:
                    lines.append(f"{head} endpoint {side} {label}: {tail(k, n, types)}")
                if len(endpoints) > MAX_SUMMARY_ENTRIES:
                    lines.append(
                        f"{head} endpoints: {len(endpoints)} fail on 2 or more pairs, "
                        f"the first {MAX_SUMMARY_ENTRIES} listed"
                    )
        logger.error("\n".join(lines))


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((8, 4), id="galaxy"), pytest.param(1, id="1chips")],
    indirect=["mesh_device"],
)
def test_noc_integrity(mesh_device, case, didt_workload_iterations, determinism_check_interval):
    if CASES[case]["sources"] in ("eth", "eth_mcast") and not SLOW_DISPATCH:
        pytest.skip("Ethernet sources need TT_METAL_SLOW_DISPATCH_MODE=1 (kernels on active Ethernet cores)")
    if CASES[case]["sources"] == "mcast" and not SLOW_DISPATCH:
        pytest.skip("Multicast needs TT_METAL_SLOW_DISPATCH_MODE=1: fast dispatch multicasts on VC 5 itself")
    test = NocIntegrityTest(
        mesh_device,
        case,
        OpParameter([32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),  # unused activation
        [],
        out_mem_config=None,
        out_dtype=None,
        program_config=None,
        compute_config=None,
        loop_count=didt_workload_iterations,
        # The NOC results are judged at determinism checks, so without an interval check every pass.
        determinism_check_enabled=True,
        determinism_check_interval=determinism_check_interval if determinism_check_interval > 0 else 1,
    )
    test.run_op_test()
