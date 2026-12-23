// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#ifndef NOC_INTEGRITY_TYPES_HPP
#define NOC_INTEGRITY_TYPES_HPP

#include <stdint.h>

enum : uint32_t {
    NOC_PATTERN_WALKING_ONES,
    NOC_PATTERN_WALKING_ZEROES,
    NOC_PATTERN_CHECKERBOARD,
    NOC_PATTERN_CHECKERBOARD_INV,
    NOC_PATTERN_ADDRESS,
    NOC_PATTERN_PRBS,
    NOC_PATTERN_COUNT,
    // A record's pattern for multicast atomic increments (NOC_MCAST_SYNC_ATOMIC)
    NOC_PATTERN_ATOMIC = NOC_PATTERN_COUNT,
};

// NOC_PROGRESS_L1_ECC_HALT: where tt-metal's L1 ECC halt record is on a Blackhole Tensix core (MEM_L1_ECC_HALT_BASE),
// else 0. The host reads the record of a source that stopped, to tell an L1 ECC halt from a NOC hang; Python has no
// binding for the address.
enum : uint32_t {
    NOC_PROGRESS_HEARTBEAT,
    NOC_PROGRESS_STATE,
    NOC_PROGRESS_DEST,
    NOC_PROGRESS_PATTERN,
    NOC_PROGRESS_ITERATION,
    NOC_PROGRESS_TXN,
    NOC_PROGRESS_L1_ECC_HALT,
    NOC_PROGRESS_WORDS,
};

enum : uint32_t {
    NOC_STATE_RUNNING = 0x52554e00,
    NOC_STATE_DONE = 0x444f4e45,
    NOC_STATE_ABORTED = 0x41425254,
};

enum : uint32_t {
    NOC_RESULT_STATUS,
    NOC_RESULT_MISMATCHES,
    NOC_RESULT_FIRST_OFFSET,
    NOC_RESULT_EXPECTED,
    NOC_RESULT_ACTUAL,
    NOC_RESULT_PATTERN,
    NOC_RESULT_ITERATION,
    NOC_RESULT_TRANSFERS,
    NOC_RESULT_TXN,
    NOC_RESULT_TXN_MASK,  // bit n set: transaction type n read back wrong at least once
    NOC_RESULT_WORDS,
};

// Every destination runs every transaction type, for each pattern and iteration: VC 0-3, unlinked and linked,
// at the full packet size and at one flit. A transaction type is numbered by these bits.
enum : uint32_t {
    NOC_TXN_VC_MASK = 0x3,
    NOC_TXN_LINKED = 1u << 2,
    NOC_TXN_SMALL = 1u << 3,  // NOC_SMALL_PACKET bytes instead of the packet size
    NOC_TXNS = 16,
    NOC_SMALL_PACKET = 64,
};

enum : uint32_t {
    NOC_STATUS_NOT_RUN,
    NOC_STATUS_DONE,
    NOC_STATUS_WRITE_TIMEOUT,
    NOC_STATUS_READ_TIMEOUT,
    NOC_STATUS_HANG,  // set by the host when a source stops making progress
};

// A destination whose x is NOC_DEST_DRAM_BANK addresses DRAM bank y (address = offset inside the bank) through the
// firmware's per-NOC bank table, which picks that bank's endpoint for the kernel's NOC. The host
// (tests/didt/test_noc_integrity.py) cannot look up DRAM endpoints per NOC from Python.
enum : uint32_t { NOC_DEST_DRAM_BANK = 0xFFFF };

// A destination whose x is NOC_DEST_PCIE is host memory through the PCIe tile (Blackhole): the address is an offset in
// the PCIe window, where host channel 0 starts; y is unused.
enum : uint32_t { NOC_DEST_PCIE = 0xFFFE };

// A destination whose x carries NOC_DEST_READ_ONLY is never written: the kernel reads NOC_READ_ONLY_WORDS words from
// (x without the flag, y, address) and compares them with the golden words that follow the destinations in the runtime
// args. For memory a test must not write (ARC).
enum : uint32_t { NOC_DEST_READ_ONLY = 0x10000, NOC_READ_ONLY_WORDS = 16 };

// A destination whose x carries NOC_DEST_UNLINKED (X280) runs only the unlinked transaction types, as host memory and
// read-only destinations do: linked writes were never tried on them. NOC_DEST_FLAGS: both flags, above the coordinate.
enum : uint32_t { NOC_DEST_UNLINKED = 0x20000, NOC_DEST_FLAGS = 0x30000 };

// Test-only fault (the host's NOC_TEST_INJECT_*): the compile args inject_txn, inject_x and inject_y flip one read-back
// bit in every pattern pass of that transaction type to that destination (x without its flags). NOC_INJECT_ANY: no
// fault as inject_txn, any destination as inject_x / inject_y.
enum : uint32_t { NOC_INJECT_ANY = 0xFFFFFFFF };

// Multicast (compile arg mcast = 1, the host's from_tensix_multicast case): transaction types 16-31. Linked and 64 B
// keep their unicast bits; multicast writes take the broadcast VCs, so bit 0 picks VC 5 instead of VC 4, and bit 1 is
// loopback (the sender writes its own slot too: run only where it is inside the rectangle).
enum : uint32_t {
    NOC_TXN_MCAST_VC5 = 1u << 0,
    NOC_TXN_LOOPBACK = 1u << 1,
    NOC_TXN_MCAST = 1u << 4,
    NOC_MCAST_VC = 4,
};

// A multicast entry is NOC_MCAST_ENTRY_WORDS runtime words, one per core read back: x | flags, y | (acks << 16), the
// slot address (the same in every core), and the rectangle x0 | y0 << 8 | x1 << 16 | y1 << 24 in NoC0 order (start =
// low corner). A group (the entries from one with NOC_MCAST_FIRST, or from the start of the launch) is multicast once
// per pattern pass, then each entry is read back. acks: the Tensix cores in the rectangle other than the sender.
// NOC_MCAST_INSIDE: the sender is in the rectangle (loopback types run, with one more ack). NOC_MCAST_SELF: the entry
// is the sender's own slot, written only by loopback; NOC_MCAST_LEAK: a core outside the rectangle. Both are poisoned
// before the multicast, and must still hold NOC_MCAST_POISON after it unless loopback wrote the sender's own slot.
enum : uint32_t {
    NOC_MCAST_INSIDE = 0x40000,
    NOC_MCAST_SELF = 0x80000,
    NOC_MCAST_LEAK = 0x100000,
    NOC_MCAST_FIRST = 0x200000,
    NOC_MCAST_COORD = 0xFFFF,
    NOC_MCAST_ENTRY_WORDS = 4,
    NOC_MCAST_POISON = 0x5A5A5A5A,
};

// Multicast sync (compile arg mcast_sync): what production sends around its multicast data.
// NOC_MCAST_SYNC_FLAG: every chain ends with a 4-byte flag multicast from the write-register command buffer, as
// noc_semaphore_set_multicast (and its loopback variant) sends it at the end of each matmul, conv and layernorm round;
// a linked chain links its last data packet too and the flag closes it. NOC_MCAST_SYNC_ATOMIC: per group, iteration and
// unlinked full-packet type, NOC_MCAST_ATOMIC_INCS multicast atomic increments from the atomic command buffer, as
// noc_semaphore_inc_multicast sends them (never to the sender). In every slot the flag word is at slice_size and the
// counter at slice_size + NOC_MCAST_COUNTER_OFFSET, so a slot is slice_size + NOC_MCAST_SYNC_BYTES; a wrong flag or
// count is a mismatch at that offset. The sender's flag value and a zero word for counter resets are in its progress
// block, at words NOC_PROGRESS_FLAG_SRC and NOC_PROGRESS_ZERO_SRC (16-byte aligned, past the progress words).
enum : uint32_t {
    NOC_MCAST_SYNC_FLAG = 1u << 0,
    NOC_MCAST_SYNC_ATOMIC = 1u << 1,
    // Several in flight, as kernels that send several multicasts before one barrier: unlinked packets, the flag and the
    // atomic increments go out back to back, with one barrier per chain instead of one per packet
    NOC_MCAST_SYNC_BACK_TO_BACK = 1u << 2,
    NOC_MCAST_COUNTER_OFFSET = 16,
    NOC_MCAST_SYNC_BYTES = 64,
    NOC_MCAST_ATOMIC_INCS = 4,
    NOC_PROGRESS_FLAG_SRC = 8,
    NOC_PROGRESS_ZERO_SRC = 12,
};

[[maybe_unused]]
static const char* noc_pattern_name(uint32_t pattern) {
    switch (pattern) {
        case NOC_PATTERN_WALKING_ONES: return "WalkingOnes";
        case NOC_PATTERN_WALKING_ZEROES: return "WalkingZeroes";
        case NOC_PATTERN_CHECKERBOARD: return "Checkerboard";
        case NOC_PATTERN_CHECKERBOARD_INV: return "CheckerboardInv";
        case NOC_PATTERN_ADDRESS: return "Address";
        case NOC_PATTERN_PRBS: return "PRBS";
        case NOC_PATTERN_ATOMIC: return "AtomicIncrements";
        default: return "Unknown";
    }
}

#endif /* NOC_INTEGRITY_TYPES_HPP */
