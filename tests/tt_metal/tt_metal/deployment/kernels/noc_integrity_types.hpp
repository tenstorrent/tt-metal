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
};

enum : uint32_t {
    NOC_PROGRESS_HEARTBEAT,
    NOC_PROGRESS_STATE,
    NOC_PROGRESS_DEST,
    NOC_PROGRESS_PATTERN,
    NOC_PROGRESS_ITERATION,
    NOC_PROGRESS_TXN,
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

[[maybe_unused]]
static const char* noc_pattern_name(uint32_t pattern) {
    switch (pattern) {
        case NOC_PATTERN_WALKING_ONES: return "WalkingOnes";
        case NOC_PATTERN_WALKING_ZEROES: return "WalkingZeroes";
        case NOC_PATTERN_CHECKERBOARD: return "Checkerboard";
        case NOC_PATTERN_CHECKERBOARD_INV: return "CheckerboardInv";
        case NOC_PATTERN_ADDRESS: return "Address";
        case NOC_PATTERN_PRBS: return "PRBS";
        default: return "Unknown";
    }
}

#endif /* NOC_INTEGRITY_TYPES_HPP */
