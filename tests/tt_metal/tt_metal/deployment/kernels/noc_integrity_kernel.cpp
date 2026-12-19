// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

#include "args.hpp"
#include "noc_integrity_types.hpp"
#include "patterns/patterns.hpp"

#define ARGS(X)                \
    X(uint32_t, progress_addr) \
    X(uint32_t, results_addr)  \
    X(uint32_t, src_addr)      \
    X(uint32_t, readback_addr) \
    X(uint32_t, slice_size)    \
    X(uint32_t, iterations)    \
    X(uint32_t, timeout_ms)    \
    X(uint32_t, packet_size)   \
    X(uint32_t, burst)         \
    X(uint32_t, txn_mask)      \
    X(uint32_t, inject_txn)    \
    X(uint32_t, inject_x)      \
    X(uint32_t, inject_y)      \
    X(uint32_t, mcast)         \
    X(uint32_t, mcast_sync)

// Assumes a ~1.35 GHz wall clock (same as eth/common.hpp)
constexpr uint64_t CYCLES_PER_MS = 1350000ull;

#define WALL_CLOCK_L (*(volatile uint32_t*)0xFFB121F0)
#define WALL_CLOCK_H_LIVE (*(volatile uint32_t*)0xFFB121F4)

// The wall clock, read high-low-high from the live high word and retried if the high word changed. The latched
// high word that timestamp.hpp reads (0xFFB121F8) keeps tracking the clock until the tile's next register
// access, so low-then-high tears by +2^32 cycles when the low word wraps between the two reads. That ended a
// barrier wait early as a spurious 2 s timeout.
static uint64_t wall_clock() {
    for (;;) {
        const uint32_t high = WALL_CLOCK_H_LIVE;
        const uint32_t low = WALL_CLOCK_L;
        if (WALL_CLOCK_H_LIVE == high) {
            return ((uint64_t)high << 32) | low;
        }
    }
}

static bool wait_writes_flushed(uint64_t timeout_cycles) {
    const uint64_t start = wall_clock();
    for (;;) {
        invalidate_l1_cache();
        bool done;
        if constexpr (noc_mode == DM_DYNAMIC_NOC) {
            done = ncrisc_dynamic_noc_nonposted_writes_flushed(noc_index);
        } else {
            done = ncrisc_noc_nonposted_writes_flushed(noc_index);
        }
        if (done) {
            return true;
        }
        if (wall_clock() - start > timeout_cycles) {
            return false;
        }
    }
}

static bool wait_atomics_flushed(uint64_t timeout_cycles) {
    const uint64_t start = wall_clock();
    for (;;) {
        invalidate_l1_cache();
        bool done;
        if constexpr (noc_mode == DM_DYNAMIC_NOC) {
            done = ncrisc_dynamic_noc_nonposted_atomics_flushed(noc_index);
        } else {
            done = ncrisc_noc_nonposted_atomics_flushed(noc_index);
        }
        if (done) {
            return true;
        }
        if (wall_clock() - start > timeout_cycles) {
            return false;
        }
    }
}

static bool wait_reads_flushed(uint64_t timeout_cycles) {
    const uint64_t start = wall_clock();
    for (;;) {
        invalidate_l1_cache();
        bool done;
        if constexpr (noc_mode == DM_DYNAMIC_NOC) {
            done = ncrisc_dynamic_noc_reads_flushed(noc_index);
        } else {
            done = ncrisc_noc_reads_flushed(noc_index);
        }
        if (done) {
            invalidate_l1_cache();
            return true;
        }
        if (wall_clock() - start > timeout_cycles) {
            return false;
        }
    }
}

static void fill_pattern(
    volatile uint32_t* buf, uint32_t words, uint32_t pattern, uint32_t iter, uint32_t dst_addr, uint32_t prbs_seed) {
    switch (pattern) {
        case NOC_PATTERN_WALKING_ONES:
            for (uint32_t i = 0; i < words; i++) {
                buf[i] = dram_pattern_marching_ones(iter, i);
            }
            break;
        case NOC_PATTERN_WALKING_ZEROES:
            for (uint32_t i = 0; i < words; i++) {
                buf[i] = dram_pattern_marching_zeroes(iter, i);
            }
            break;
        case NOC_PATTERN_CHECKERBOARD:
        case NOC_PATTERN_CHECKERBOARD_INV:
            for (uint32_t i = 0; i < words; i++) {
                buf[i] = dram_pattern_checkerboard(pattern == NOC_PATTERN_CHECKERBOARD_INV, i);
            }
            break;
        case NOC_PATTERN_ADDRESS:
            for (uint32_t i = 0; i < words; i++) {
                buf[i] = dram_pattern_address(iter, (dst_addr >> 2) + i);
            }
            break;
        case NOC_PATTERN_PRBS:
        default: {
            uint32_t state = prbs_seed ? prbs_seed : 1u;
            for (uint32_t i = 0; i < words; i++) {
                state = dram_pattern_random_step(state);
                buf[i] = state;
            }
            break;
        }
    }
}

// A slice is one source's own region in a destination's L1 (or DRAM buffer), slice_size bytes at the source's
// slot, so concurrent sources never write the same bytes. These move a whole slice as packets of packet_bytes.
//
// Unlinked writes go through noc_async_write, so the watcher and NOC tracing see them. The dataflow API has no
// linked unicast write, so a linked slice issues every packet through the low-level call, with the VC linked on
// all but the last; the chain holds its VC from the first packet to the last. The last packet can't go through
// noc_async_write either: with the watcher's linked-transaction check on, it hangs any unicast issued while the
// previous packet left the link set.
//
// Host memory (pcie) takes the stateful PCIe calls: Blackhole's plain write never sets the address bits that route to
// PCIe, so they are set for the slice and cleared after it. Left set, later on-chip writes from this command buffer
// would go to host memory.
static void write_slice(
    uint32_t src_addr, uint64_t dst, uint32_t slice_bytes, uint32_t packet_bytes, uint32_t vc, bool linked, bool pcie) {
    if (pcie) {
        noc_async_write_set_pcie_state(dst, noc_index, vc);
    }
    for (uint32_t offset = 0; offset < slice_bytes; offset += packet_bytes) {
        const uint32_t len = slice_bytes - offset < packet_bytes ? slice_bytes - offset : packet_bytes;
        if (linked) {
            ncrisc_noc_fast_write_any_len<noc_mode>(
                noc_index,
                write_cmd_buf,
                src_addr + offset,
                dst + offset,
                len,
                vc,
                false,
                offset + len < slice_bytes,
                1,
                false);
        } else if (pcie) {
            noc_async_write_with_state(src_addr + offset, (uint32_t)dst + offset, len, noc_index);
        } else {
            noc_async_write(src_addr + offset, dst + offset, len, noc_index, vc);
        }
    }
    if (pcie) {
        noc_async_write_clear_pcie_state(noc_index);
    }
}

// The VC noc_init leaves on the read command buffer.
constexpr uint32_t NOC_DEFAULT_READ_VC = 1;

// In dedicated NOC mode noc_async_read ignores its VC argument and issues on whatever VC the read command buffer
// holds, so set it first, and put the default back after so later kernels on this core read as they expect. Setting
// the state also sets the address bits that route to PCIe for host memory (pcie), cleared once the slice is issued.
static void read_slice(
    uint64_t src, uint32_t dst_addr, uint32_t slice_bytes, uint32_t packet_bytes, uint32_t vc, bool pcie) {
    noc_async_read_one_packet_set_state<true>(src, packet_bytes, vc, noc_index);
    for (uint32_t offset = 0; offset < slice_bytes; offset += packet_bytes) {
        const uint32_t len = slice_bytes - offset < packet_bytes ? slice_bytes - offset : packet_bytes;
        if (pcie) {
            noc_async_read_with_state((uint32_t)src + offset, dst_addr + offset, len, noc_index);
        } else {
            noc_async_read(src + offset, dst_addr + offset, len, noc_index, vc);
        }
    }
    noc_async_read_one_packet_set_state<true>(src, packet_bytes, NOC_DEFAULT_READ_VC, noc_index);
    if (pcie) {
        noc_async_read_clear_pcie_state(noc_index);
    }
}

// One multicast chain: the slice as packets of packet_bytes to every core of the rectangle in dst (from
// get_noc_multicast_addr), on a broadcast VC with path reservation, as the dataflow API issues multicasts. A linked
// chain links all but its last packet: the any-length call would link the last one too and leave the chain open, and
// nothing else may go out on this NOC while it is. Each unlinked packet is a multicast of its own: as dispatch does,
// its predecessor's acks are waited for first, since path reservation can hang behind a multicast still in flight.
// Loopback writes the sender's own slot too (SRC_INCLUDE), num_dests counting it. last_linked: a 4-byte flag closes the
// chain (mcast_flag), so its last data packet is linked too, as production links data to its semaphore multicast.
// False on an ack timeout.
static bool mcast_slice(
    uint32_t src_addr,
    uint64_t dst,
    uint32_t slice_bytes,
    uint32_t packet_bytes,
    uint32_t vc,
    bool linked,
    uint32_t num_dests,
    bool loopback,
    bool last_linked,
    bool back_to_back,
    uint64_t timeout_cycles) {
    for (uint32_t offset = 0; offset < slice_bytes; offset += packet_bytes) {
        if (!linked && !back_to_back && offset > 0 && !wait_writes_flushed(timeout_cycles)) {
            return false;
        }
        const uint32_t len = slice_bytes - offset < packet_bytes ? slice_bytes - offset : packet_bytes;
        const bool link = linked && (offset + len < slice_bytes || last_linked);
        if (loopback) {
            ncrisc_noc_fast_write_any_len_loopback_src<noc_mode>(
                noc_index, write_cmd_buf, src_addr + offset, dst + offset, len, vc, true, link, num_dests, true);
        } else {
            ncrisc_noc_fast_write_any_len<noc_mode>(
                noc_index, write_cmd_buf, src_addr + offset, dst + offset, len, vc, true, link, num_dests, true);
        }
    }
    return true;
}

// The 4-byte flag that ends a chain (NOC_MCAST_SYNC_FLAG): from flag_src_addr in the sender's L1 to the flag word of
// every core of the rectangle, on the write-register command buffer with path reservation, as
// noc_semaphore_set_multicast and its loopback variant send it, but on the transaction type's VC (the API's loopback
// variant has VC 4 only).
static void mcast_flag(uint32_t flag_src_addr, uint64_t flag_dst, uint32_t vc, uint32_t num_dests, bool loopback) {
    if (loopback) {
        ncrisc_noc_fast_write_any_len_loopback_src<noc_mode>(
            noc_index, write_reg_cmd_buf, flag_src_addr, flag_dst, 4, vc, true, false, num_dests, true);
    } else {
        ncrisc_noc_fast_write_any_len<noc_mode>(
            noc_index, write_reg_cmd_buf, flag_src_addr, flag_dst, 4, vc, true, false, num_dests, true);
    }
}

// Records a mismatch at offset in r, the first one's details only if r has none yet.
static void record_mismatch(
    volatile uint32_t* r,
    uint32_t offset,
    uint32_t expected,
    uint32_t actual,
    uint32_t pattern,
    uint32_t iter,
    uint32_t txn) {
    if (r[NOC_RESULT_MISMATCHES] == 0) {
        r[NOC_RESULT_FIRST_OFFSET] = offset;
        r[NOC_RESULT_EXPECTED] = expected;
        r[NOC_RESULT_ACTUAL] = actual;
        r[NOC_RESULT_PATTERN] = pattern;
        r[NOC_RESULT_ITERATION] = iter;
        r[NOC_RESULT_TXN] = txn;
    }
    r[NOC_RESULT_MISMATCHES] = r[NOC_RESULT_MISMATCHES] + 1;
    r[NOC_RESULT_TXN_MASK] = r[NOC_RESULT_TXN_MASK] | (1u << txn);
}

// Records where a barrier timed out and marks the kernel aborted; the caller then returns.
static void abort_on_timeout(
    volatile uint32_t* progress, volatile uint32_t* r, uint32_t status, uint32_t pattern, uint32_t iter, uint32_t txn) {
    r[NOC_RESULT_STATUS] = status;
    r[NOC_RESULT_PATTERN] = pattern;
    r[NOC_RESULT_ITERATION] = iter;
    r[NOC_RESULT_TXN] = txn;
    progress[NOC_PROGRESS_STATE] = NOC_STATE_ABORTED;
}

static uint32_t mcast_arg(uint32_t entry, uint32_t word) {
    return get_arg_val<uint32_t>(2 + entry * NOC_MCAST_ENTRY_WORDS + word);
}

// The multicast case (compile arg mcast): an entry per core read back (see noc_integrity_types.hpp). Group-outer: for
// each pattern pass the cores that must not receive are poisoned, the slice is multicast once to the group's rectangle
// and every ack is waited for, then each entry is read back with unicast reads and compared with what it must hold: the
// slice, or the poison. One record per entry, as for unicast destinations. False when a barrier timed out.
static bool run_mcast(
    uint32_t num_entries,
    uint32_t seed,
    uint32_t words,
    uint32_t src_addr,
    uint32_t readback_addr,
    uint32_t slice_size,
    uint32_t packet_size,
    uint32_t burst,
    uint32_t iterations,
    uint32_t txn_mask,
    uint64_t timeout_cycles,
    uint32_t inject_txn,
    uint32_t inject_x,
    uint32_t inject_y,
    uint32_t mcast_sync,
    volatile uint32_t* progress,
    volatile uint32_t* results,
    volatile uint32_t* src,
    volatile uint32_t* rb) {
    const bool flags = mcast_sync & NOC_MCAST_SYNC_FLAG;
    const bool atomics = mcast_sync & NOC_MCAST_SYNC_ATOMIC;
    const bool back_to_back = mcast_sync & NOC_MCAST_SYNC_BACK_TO_BACK;
    const uint32_t slot_bytes = slice_size + (mcast_sync ? NOC_MCAST_SYNC_BYTES : 0);
    volatile uint32_t* flag_src = progress + NOC_PROGRESS_FLAG_SRC;
    volatile uint32_t* zero_src = progress + NOC_PROGRESS_ZERO_SRC;
    for (uint32_t i = 0; i < 4; i++) {
        zero_src[i] = 0;
    }
    uint32_t flag_seq = 0;  // the flag value: one more for every chain, so a lost flag write leaves the last one

    for (uint32_t g = 0; g < num_entries;) {
        uint32_t end = g + 1;
        while (end < num_entries && !(mcast_arg(end, 0) & NOC_MCAST_FIRST)) {
            end++;
        }
        const bool inside = mcast_arg(g, 0) & NOC_MCAST_INSIDE;
        const uint32_t acks = mcast_arg(g, 1) >> 16;
        const uint32_t dst_addr = mcast_arg(g, 2);
        const uint32_t rect = mcast_arg(g, 3);
        const uint32_t x0 = rect & 0xFF, y0 = (rect >> 8) & 0xFF, x1 = (rect >> 16) & 0xFF, y1 = rect >> 24;
        // NoC1 runs from the high corner, and nothing below swaps the corners for it
        const uint64_t mcast_dst = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, dst_addr)
                                                  : get_noc_multicast_addr(x1, y1, x0, y0, dst_addr);
        const uint32_t flag_addr = dst_addr + slice_size;
        const uint32_t counter_addr = flag_addr + NOC_MCAST_COUNTER_OFFSET;
        const uint64_t flag_dst = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, flag_addr)
                                                 : get_noc_multicast_addr(x1, y1, x0, y0, flag_addr);
        const uint64_t counter_dst = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, counter_addr)
                                                    : get_noc_multicast_addr(x1, y1, x0, y0, counter_addr);
        volatile uint32_t* first = results + g * NOC_RESULT_WORDS;
        progress[NOC_PROGRESS_DEST] = g;

        for (uint32_t iter = 0; iter < iterations; iter++) {
            progress[NOC_PROGRESS_ITERATION] = iter;
            for (uint32_t txn = NOC_TXN_MCAST; txn < 2 * NOC_TXN_MCAST; txn++) {
                const bool loopback = txn & NOC_TXN_LOOPBACK;
                if (!(txn_mask & (1u << txn)) || (loopback && !inside)) {
                    continue;
                }
                const uint32_t vc = NOC_MULTICAST_WRITE_VC + (txn & NOC_TXN_MCAST_VC5);
                const bool linked = txn & NOC_TXN_LINKED;
                const uint32_t packet_bytes = (txn & NOC_TXN_SMALL) ? NOC_SMALL_PACKET : packet_size;
                const uint32_t num_dests = acks + (loopback ? 1 : 0);
                progress[NOC_PROGRESS_TXN] = txn;

                for (uint32_t pattern = 0; pattern < NOC_PATTERN_COUNT; pattern++) {
                    progress[NOC_PROGRESS_PATTERN] = pattern;
                    fill_pattern(
                        src, words, pattern, iter, dst_addr, seed ^ (g << 16) ^ (iter << 8) ^ (txn << 3) ^ pattern);

                    // Poison the slots that must not receive, and the sender's own (written only by loopback)
                    bool poisoned = false;
                    for (uint32_t e = g; e < end; e++) {
                        const uint32_t xw = mcast_arg(e, 0);
                        if (!(xw & (NOC_MCAST_SELF | NOC_MCAST_LEAK))) {
                            continue;
                        }
                        if (!poisoned) {
                            for (uint32_t i = 0; i < slot_bytes / sizeof(uint32_t); i++) {
                                rb[i] = NOC_MCAST_POISON;
                            }
                            poisoned = true;
                        }
                        const uint64_t at =
                            get_noc_addr(xw & NOC_MCAST_COORD, mcast_arg(e, 1) & NOC_MCAST_COORD, dst_addr);
                        write_slice(readback_addr, at, slot_bytes, packet_size, NOC_UNICAST_WRITE_VC, false, false);
                    }
                    if (poisoned && !wait_writes_flushed(timeout_cycles)) {
                        abort_on_timeout(progress, first, NOC_STATUS_WRITE_TIMEOUT, pattern, iter, txn);
                        return false;
                    }

                    for (uint32_t b = 0; b < burst; b++) {
                        if (flags) {
                            flag_seq++;
                            *flag_src = flag_seq;  // as production writes its own flag word, then multicasts it
                        }
                        bool ok = mcast_slice(
                            src_addr,
                            mcast_dst,
                            slice_size,
                            packet_bytes,
                            vc,
                            linked,
                            num_dests,
                            loopback,
                            flags,
                            back_to_back,
                            timeout_cycles);
                        if (ok && flags) {  // unlinked: the data is acked before its flag goes out
                            ok = linked || back_to_back || wait_writes_flushed(timeout_cycles);
                            if (ok) {
                                mcast_flag((uint32_t)flag_src, flag_dst, vc, num_dests, loopback);
                            }
                        }
                        if (!ok || !wait_writes_flushed(timeout_cycles)) {
                            abort_on_timeout(progress, first, NOC_STATUS_WRITE_TIMEOUT, pattern, iter, txn);
                            return false;
                        }
                    }

                    for (uint32_t e = g; e < end; e++) {
                        const uint32_t xw = mcast_arg(e, 0);
                        const uint32_t x = xw & NOC_MCAST_COORD, y = mcast_arg(e, 1) & NOC_MCAST_COORD;
                        volatile uint32_t* r = results + e * NOC_RESULT_WORDS;
                        progress[NOC_PROGRESS_DEST] = e;
                        read_slice(
                            get_noc_addr(x, y, dst_addr),
                            readback_addr,
                            slice_size + (flags ? NOC_MCAST_COUNTER_OFFSET : 0),
                            packet_bytes,
                            NOC_DEFAULT_READ_VC,
                            false);
                        if (!wait_reads_flushed(timeout_cycles)) {
                            abort_on_timeout(progress, r, NOC_STATUS_READ_TIMEOUT, pattern, iter, txn);
                            return false;
                        }
                        const bool injected = txn == inject_txn && (inject_x == NOC_INJECT_ANY || x == inject_x) &&
                                              (inject_y == NOC_INJECT_ANY || y == inject_y);
                        if (injected) {  // test-only fault, in the data and in the flag
                            rb[0] = rb[0] ^ 1u;
                            rb[words] = rb[words] ^ 1u;
                        }

                        const bool gets_slice = !(xw & NOC_MCAST_LEAK) && (!(xw & NOC_MCAST_SELF) || loopback);
                        uint32_t mismatches = 0;
                        for (uint32_t i = 0; i < words; i++) {
                            const uint32_t expected = gets_slice ? src[i] : NOC_MCAST_POISON;
                            const uint32_t actual = rb[i];
                            if (expected != actual) {
                                if (r[NOC_RESULT_MISMATCHES] == 0 && mismatches == 0) {
                                    r[NOC_RESULT_FIRST_OFFSET] = i * sizeof(uint32_t);
                                    r[NOC_RESULT_EXPECTED] = expected;
                                    r[NOC_RESULT_ACTUAL] = actual;
                                    r[NOC_RESULT_PATTERN] = pattern;
                                    r[NOC_RESULT_ITERATION] = iter;
                                    r[NOC_RESULT_TXN] = txn;
                                }
                                mismatches++;
                            }
                        }
                        r[NOC_RESULT_MISMATCHES] = r[NOC_RESULT_MISMATCHES] + mismatches;
                        if (mismatches) {
                            r[NOC_RESULT_TXN_MASK] = r[NOC_RESULT_TXN_MASK] | (1u << txn);
                        }
                        if (flags) {  // the 4-byte flag: this chain's value, or the poison where nothing may land
                            const uint32_t expected = gets_slice ? flag_seq : NOC_MCAST_POISON;
                            if (rb[words] != expected) {
                                record_mismatch(r, slice_size, expected, rb[words], pattern, iter, txn);
                            }
                        }
                        r[NOC_RESULT_TRANSFERS] = r[NOC_RESULT_TRANSFERS] + 1;
                        progress[NOC_PROGRESS_HEARTBEAT] = progress[NOC_PROGRESS_HEARTBEAT] + 1;
                    }
                }

                // Multicast atomic increments (NOC_MCAST_SYNC_ATOMIC), on the unlinked full-packet types (VC 4 and 5):
                // every counter reset to 0, then NOC_MCAST_ATOMIC_INCS increments, each acked before the next, as
                // noc_semaphore_inc_multicast sends them. The sender is never a destination: its own counter, like a
                // leak entry's, must stay 0.
                if (atomics && !linked && !loopback && !(txn & NOC_TXN_SMALL)) {
                    progress[NOC_PROGRESS_PATTERN] = NOC_PATTERN_ATOMIC;
                    for (uint32_t e = g; e < end; e++) {
                        const uint32_t xw = mcast_arg(e, 0);
                        const uint64_t at =
                            get_noc_addr(xw & NOC_MCAST_COORD, mcast_arg(e, 1) & NOC_MCAST_COORD, counter_addr);
                        noc_async_write(
                            (uint32_t)zero_src, at, NOC_MCAST_COUNTER_OFFSET, noc_index, NOC_UNICAST_WRITE_VC);
                    }
                    if (!wait_writes_flushed(timeout_cycles)) {
                        abort_on_timeout(progress, first, NOC_STATUS_WRITE_TIMEOUT, NOC_PATTERN_ATOMIC, iter, txn);
                        return false;
                    }
                    for (uint32_t k = 0; k < NOC_MCAST_ATOMIC_INCS; k++) {
                        noc_semaphore_inc_multicast(counter_dst, 1, acks, noc_index, vc);
                        if ((!back_to_back || k + 1 == NOC_MCAST_ATOMIC_INCS) &&
                            !wait_atomics_flushed(timeout_cycles)) {
                            abort_on_timeout(progress, first, NOC_STATUS_WRITE_TIMEOUT, NOC_PATTERN_ATOMIC, iter, txn);
                            return false;
                        }
                    }
                    for (uint32_t e = g; e < end; e++) {
                        const uint32_t xw = mcast_arg(e, 0);
                        const uint32_t x = xw & NOC_MCAST_COORD, y = mcast_arg(e, 1) & NOC_MCAST_COORD;
                        volatile uint32_t* r = results + e * NOC_RESULT_WORDS;
                        progress[NOC_PROGRESS_DEST] = e;
                        read_slice(
                            get_noc_addr(x, y, counter_addr),
                            readback_addr,
                            NOC_MCAST_COUNTER_OFFSET,
                            NOC_MCAST_COUNTER_OFFSET,
                            NOC_DEFAULT_READ_VC,
                            false);
                        if (!wait_reads_flushed(timeout_cycles)) {
                            abort_on_timeout(progress, r, NOC_STATUS_READ_TIMEOUT, NOC_PATTERN_ATOMIC, iter, txn);
                            return false;
                        }
                        if (txn == inject_txn && (inject_x == NOC_INJECT_ANY || x == inject_x) &&
                            (inject_y == NOC_INJECT_ANY || y == inject_y)) {  // test-only fault, in the count
                            rb[0] = rb[0] ^ 1u;
                        }
                        const uint32_t expected = (xw & (NOC_MCAST_SELF | NOC_MCAST_LEAK)) ? 0 : NOC_MCAST_ATOMIC_INCS;
                        if (rb[0] != expected) {
                            record_mismatch(
                                r,
                                slice_size + NOC_MCAST_COUNTER_OFFSET,
                                expected,
                                rb[0],
                                NOC_PATTERN_ATOMIC,
                                iter,
                                txn);
                        }
                        r[NOC_RESULT_TRANSFERS] = r[NOC_RESULT_TRANSFERS] + 1;
                        progress[NOC_PROGRESS_HEARTBEAT] = progress[NOC_PROGRESS_HEARTBEAT] + 1;
                    }
                }
            }
        }
        for (uint32_t e = g; e < end; e++) {
            results[e * NOC_RESULT_WORDS + NOC_RESULT_STATUS] = NOC_STATUS_DONE;
        }
        g = end;
    }
    return true;
}

void kernel_main() {
    ARG_INIT(ARGS);

    const uint32_t seed = get_arg_val<uint32_t>(0);
    const uint32_t num_dests = get_arg_val<uint32_t>(1);
    const uint32_t words = slice_size / sizeof(uint32_t);
    const uint64_t timeout_cycles = (uint64_t)timeout_ms * CYCLES_PER_MS;

    volatile uint32_t* progress = (volatile uint32_t*)progress_addr;
    volatile uint32_t* results = (volatile uint32_t*)results_addr;
    volatile uint32_t* src = (volatile uint32_t*)src_addr;
    volatile uint32_t* rb = (volatile uint32_t*)readback_addr;

    progress[NOC_PROGRESS_HEARTBEAT] = 0;
    progress[NOC_PROGRESS_STATE] = NOC_STATE_RUNNING;
#if defined(MEM_L1_ECC_HALT_BASE) && !defined(COMPILE_FOR_ERISC) && !defined(COMPILE_FOR_IDLE_ERISC) && \
    !defined(COMPILE_FOR_AERISC)
    progress[NOC_PROGRESS_L1_ECC_HALT] = MEM_L1_ECC_HALT_BASE;
#else
    progress[NOC_PROGRESS_L1_ECC_HALT] = 0;
#endif

    for (uint32_t d = 0; d < num_dests; d++) {
        volatile uint32_t* r = results + d * NOC_RESULT_WORDS;
        for (uint32_t w = 0; w < NOC_RESULT_WORDS; w++) {
            r[w] = 0;
        }
        r[NOC_RESULT_STATUS] = NOC_STATUS_NOT_RUN;
    }

    if constexpr (mcast != 0) {
        const bool done = run_mcast(
            num_dests,
            seed,
            words,
            src_addr,
            readback_addr,
            slice_size,
            packet_size,
            burst,
            iterations,
            txn_mask,
            timeout_cycles,
            inject_txn,
            inject_x,
            inject_y,
            mcast_sync,
            progress,
            results,
            src,
            rb);
        reset_noc_trid_barrier_counter();  // multicasts leave the transaction-ID counters non-zero
        if (done) {
            progress[NOC_PROGRESS_STATE] = NOC_STATE_DONE;
        }
        return;
    }

    // Destination-outer, so a later abort can never leave a partially tested destination marked done.
    for (uint32_t d = 0; d < num_dests; d++) {
        const uint32_t x = get_arg_val<uint32_t>(2 + d * 3);
        const uint32_t y = get_arg_val<uint32_t>(3 + d * 3);
        const uint32_t dst_addr = get_arg_val<uint32_t>(4 + d * 3);
        const bool pcie = x == NOC_DEST_PCIE;
        const bool read_only = x & NOC_DEST_READ_ONLY;
        // Host memory, read-only and X280 destinations run only the unlinked transaction types (NOC_DEST_UNLINKED)
        const bool unlinked_only = pcie || (x & NOC_DEST_FLAGS);
        uint64_t dst_noc_addr = x == NOC_DEST_DRAM_BANK ? get_noc_addr_from_bank_id<true>(y, dst_addr, noc_index)
                                                        : get_noc_addr(x & ~NOC_DEST_FLAGS, y, dst_addr);
        if (pcie) {
            dst_noc_addr = uint64_t(NOC_XY_PCIE_ENCODING(PCIE_NOC_X, PCIE_NOC_Y)) | dst_addr;
        }
        // A read-only destination is checked against the golden words after the destinations, kept in src.
        const uint32_t check_words = read_only ? NOC_READ_ONLY_WORDS : words;
        for (uint32_t i = 0; read_only && i < check_words; i++) {
            src[i] = get_arg_val<uint32_t>(2 + num_dests * 3 + i);
        }
        volatile uint32_t* r = results + d * NOC_RESULT_WORDS;
        progress[NOC_PROGRESS_DEST] = d;
        const bool inject_here = (inject_x == NOC_INJECT_ANY || (x & ~NOC_DEST_FLAGS) == inject_x) &&
                                 (inject_y == NOC_INJECT_ANY || y == inject_y);

        for (uint32_t iter = 0; iter < iterations; iter++) {
            progress[NOC_PROGRESS_ITERATION] = iter;
            // Transaction-outer, so consecutive transfers to a destination always carry different data, and a
            // write that never lands can't pass by reading back the previous transfer's identical bytes.
            for (uint32_t txn = 0; txn < NOC_TXNS; txn++) {
                // txn_mask bit n runs transaction type n (all 16 for the full matrix; one for a single-VC screen)
                if (!(txn_mask & (1u << txn)) || (unlinked_only && (txn & NOC_TXN_LINKED))) {
                    continue;
                }
                const uint32_t vc = txn & NOC_TXN_VC_MASK;
                const bool linked = txn & NOC_TXN_LINKED;
                const uint32_t packet_bytes = (txn & NOC_TXN_SMALL) ? NOC_SMALL_PACKET : packet_size;
                progress[NOC_PROGRESS_TXN] = txn;

                for (uint32_t pattern = 0; pattern < NOC_PATTERN_COUNT; pattern++) {
                    progress[NOC_PROGRESS_PATTERN] = pattern;

                    if (!read_only) {
                        fill_pattern(
                            src, words, pattern, iter, dst_addr, seed ^ (d << 16) ^ (iter << 8) ^ (txn << 3) ^ pattern);
                    }
                    for (uint32_t i = 0; i < check_words; i++) {
                        rb[i] = ~src[i];
                    }

                    // NOC_TEST_BURST > 1 rewrites the slice that many times before the barrier, keeping more packets in
                    // flight, like the fabric EDM does when forwarding to local cores.
                    for (uint32_t b = 0; b < (read_only ? 0 : burst); b++) {
                        write_slice(src_addr, dst_noc_addr, slice_size, packet_bytes, vc, linked, pcie);
                    }
                    if (!wait_writes_flushed(timeout_cycles)) {
                        abort_on_timeout(progress, r, NOC_STATUS_WRITE_TIMEOUT, pattern, iter, txn);
                        return;
                    }

                    // Read back on the same VC and packet size.
                    read_slice(dst_noc_addr, readback_addr, check_words * sizeof(uint32_t), packet_bytes, vc, pcie);
                    if (!wait_reads_flushed(timeout_cycles)) {
                        abort_on_timeout(progress, r, NOC_STATUS_READ_TIMEOUT, pattern, iter, txn);
                        return;
                    }
                    if (txn == inject_txn && inject_here) {  // test-only fault (NOC_INJECT_ANY: never)
                        rb[0] = rb[0] ^ 1u;
                    }

                    uint32_t mismatches = 0;
                    for (uint32_t i = 0; i < check_words; i++) {
                        const uint32_t expected = src[i];
                        const uint32_t actual = rb[i];
                        if (expected != actual) {
                            if (r[NOC_RESULT_MISMATCHES] == 0 && mismatches == 0) {
                                r[NOC_RESULT_FIRST_OFFSET] = i * sizeof(uint32_t);
                                r[NOC_RESULT_EXPECTED] = expected;
                                r[NOC_RESULT_ACTUAL] = actual;
                                r[NOC_RESULT_PATTERN] = pattern;
                                r[NOC_RESULT_ITERATION] = iter;
                                r[NOC_RESULT_TXN] = txn;
                            }
                            mismatches++;
                        }
                    }
                    r[NOC_RESULT_MISMATCHES] = r[NOC_RESULT_MISMATCHES] + mismatches;
                    if (mismatches) {
                        r[NOC_RESULT_TXN_MASK] = r[NOC_RESULT_TXN_MASK] | (1u << txn);
                    }
                    r[NOC_RESULT_TRANSFERS] = r[NOC_RESULT_TRANSFERS] + 1;
                    progress[NOC_PROGRESS_HEARTBEAT] = progress[NOC_PROGRESS_HEARTBEAT] + 1;
                }
            }
        }
        r[NOC_RESULT_STATUS] = NOC_STATUS_DONE;
    }

    progress[NOC_PROGRESS_STATE] = NOC_STATE_DONE;
}
