// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar IDMA bandwidth / latency sweep kernel (test ids 913-917, 919-922).
//
// Every DM thread of this kernel copies `num_tiles` tiles of `tile_size` bytes from its own src
// region to its own dst region (region = thread_id * region_bytes), L1 -> L1 on the same Tensix:
//   - IDMA mode (use_noc = 0): one IDMA transaction per tile, `push_both_addrgen_0()` +
//     `issue_cmdbuf_0()`. src and dst addresses come from the hardware address generator,
//     continuous (inner-loop stride = tile_size). The request VC auto-increments and wraps over
//     the 8 IDMA VCs, so transactions round-robin across the 8 IDMA engines; each thread starts
//     on a different VC (thread_id % 8).
//       - packet_bytes > 0 programs MAX_BYTES_IN_PACKET, splitting every tile into
//         ceil(tile_size / packet_bytes) packets; with vc_inc_per_packet the request VC advances
//         per packet instead of per transaction, spreading one tile over several engines.
//   - NOC mode (use_noc = 1): the same issue path as the IDMA, so both pay the same RISC-V cost: the
//     address generator produces src/dst, `push_both_addrgen_0()` + `issue_write_cmdbuf_0()` sends one
//     non-posted NOC write per tile to this core's own L1 (loopback to noc_x/noc_y) on the NOC write
//     VC, and the wait spins on the command buffer's write-ack counter. MAX_BYTES_IN_PACKET is
//     packet_bytes, or 8 KB (NOC_OVERLAY_MAX_BYTES_IN_PACKET, as noc_async_write uses) when 0.
//   - wait_per_tile = 1 waits for every transaction to complete before issuing the next one
//     (one transaction in flight: latency-bound); 0 issues all tiles, then waits once
//     (pipelined: throughput-bound).
//
// Timing: every thread reads rdcycle itself, right before its first issue and right after its
// completion wait, inside the issue function, so no barrier and no instruction-cache miss falls
// in the window: the threads meet at a barrier before it and after it, and each issue function is
// called once with zero tiles beforehand to bring its single 128 B block into the instruction
// cache. Each thread publishes its start and end (low 32 bits) and thread 0 the sweep parameters
// in the host-provided result buffer through the uncached L1 alias. The host takes the interval
// from the earliest start to the latest end (the DM harts share a cycle count: they leave reset
// together and run on the same clock) and computes bandwidth as
// num_threads * num_tiles * tile_size / cycles, in bytes per DM (overlay) clock cycle.
//
// Diagnostic (outside the timed region): after the closing barrier each thread counts how many of
// its tiles have their last word in dst and publishes the count in
// results[RES_TILES_LANDED_BASE + thread_id]. A count below num_tiles means the completion
// signal ran ahead of the data and the cycle count undercounts; the host fails the point.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/kernel_thread_globals.h"  // get_my_thread_id / get_num_threads / sync_threads
#include "dev_mem_map.h"                // MEM_L1_UNCACHED_BASE
#include "experimental/kernel_args.h"   // get_arg(args::name)
#include "internal/tt-2xx/quasar/overlay/addrgen_api.hpp"
#include "internal/tt-2xx/quasar/overlay/cmdbuff_api.hpp"
#include "risc_common.h"  // get_timestamp (rdcycle)

using namespace overlay;

namespace {
// Result buffer layout (uint32 words). Must match ResultWord in test_quasar_idma_perf.cpp.
constexpr uint32_t RES_MAX_THREADS = 8;
constexpr uint32_t RES_NUM_TILES = 0;
constexpr uint32_t RES_TILE_SIZE = 1;
constexpr uint32_t RES_NUM_THREADS = 2;
constexpr uint32_t RES_PACKET_BYTES = 3;
constexpr uint32_t RES_VC_INC_PER_PACKET = 4;
constexpr uint32_t RES_WAIT_PER_TILE = 5;
constexpr uint32_t RES_USE_NOC = 6;
// One word per thread in each array.
constexpr uint32_t RES_TILES_LANDED_BASE = 8;
constexpr uint32_t RES_T_START_BASE = RES_TILES_LANDED_BASE + RES_MAX_THREADS;
constexpr uint32_t RES_T_END_BASE = RES_T_START_BASE + RES_MAX_THREADS;

inline volatile uint32_t* uncached_u32(uint32_t l1_addr) {
    return reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(l1_addr + MEM_L1_UNCACHED_BASE));
}

// Address generator 0: continuous src and dst, one tile per push.
inline void setup_addrgen(uint32_t my_src, uint32_t my_dst, uint32_t tile_size, uint64_t my_bytes) {
    reset_addrgen_0();
    setup_src_base_start_addrgen_0(my_src);
    setup_src_inner_loop_addrgen_0(tile_size, my_bytes + 1);
    setup_dest_base_start_addrgen_0(my_dst);
    setup_dest_inner_loop_addrgen_0(tile_size, my_bytes + 1);
}

struct Window {
    uint64_t start;
    uint64_t end;
};

// The timed issue loops: rdcycle, one address-generator push + one command-buffer issue per tile, the completion wait,
// rdcycle. Each lives in its own 128 B-aligned function that fits in one 128 B block, so its placement in the
// instruction cache is the same in every build and for both modes. Placement moved the result by up to ~110 cycles per
// run (one extra block fetch when the function straddled a 128 B boundary) and the IDMA loop between 7.5 and 8.3 DM
// cycles per transaction.
__attribute__((noinline, aligned(128))) Window issue_idma_tiles(uint32_t num_tiles, uint32_t wait_per_tile) {
    const uint64_t start = get_timestamp();
    for (uint32_t i = 0; i < num_tiles; ++i) {
        push_both_addrgen_0();
        issue_cmdbuf_0();
        if (wait_per_tile) {
            while (!idma_acked_cmdbuf_0()) {
            }
        }
    }
    while (!idma_acked_cmdbuf_0()) {
    }
    return {start, get_timestamp()};
}

__attribute__((noinline, aligned(128))) Window issue_noc_tiles(uint32_t num_tiles, uint32_t wait_per_tile) {
    const uint64_t start = get_timestamp();
    for (uint32_t i = 0; i < num_tiles; ++i) {
        push_both_addrgen_0();
        issue_write_cmdbuf_0();
        if (wait_per_tile) {
            while (!noc_nonposted_writes_acked_cmdbuf_0()) {
            }
        }
    }
    while (!noc_nonposted_writes_acked_cmdbuf_0()) {
    }
    return {start, get_timestamp()};
}

// Program cmdbuf 0 + addrgen 0 for addrgen-driven non-posted NOC writes of tile_size bytes to own_coord (loopback).
inline void setup_noc(
    uint32_t my_src,
    uint32_t my_dst,
    uint32_t tile_size,
    uint64_t my_bytes,
    uint32_t packet_bytes,
    uint64_t own_coord) {
    // reset_cmdbuf_0() first: the addrgen base-start helpers write the command buffer's SRC_BASE / DEST_BASE.
    reset_cmdbuf_0();
    setup_addrgen(my_src, my_dst, tile_size, my_bytes);
    setup_as_copy_cmdbuf_0(NocTransferConfig{.write = true, .posted = false});
    setup_ongoing_cmdbuf_0(AutoIncConfig{});
    setup_vcs_cmdbuf_0(NocVcs::WRITE);
    setup_trids_cmdbuf_0(CMDBUF_DEF_TRID);
    // Default: the 8 KB packet cap the firmware programs for noc_async_write (the reset value is 64 KB).
    setup_max_bytes_in_packet_cmdbuf_0(packet_bytes != 0 ? packet_bytes : NOC_OVERLAY_MAX_BYTES_IN_PACKET);
    // Coordinates only; the addresses come from the address generator on every push.
    set_src_cmdbuf_0(my_src, own_coord);
    set_dest_cmdbuf_0(my_dst, own_coord);
    set_len_cmdbuf_0(tile_size);
}

// Program cmdbuf 0 + addrgen 0 for addrgen-driven IDMA L1 -> L1 copies of tile_size bytes.
inline void setup_idma(
    uint32_t my_src,
    uint32_t my_dst,
    uint32_t tile_size,
    uint64_t my_bytes,
    uint32_t packet_bytes,
    bool vc_inc_per_packet,
    uint32_t thread_id) {
    // Reset the command buffer BEFORE the address generator setup: the addrgen base-start helpers
    // program the command buffer's SRC_BASE / DEST_BASE registers, which reset_cmdbuf_0() clears.
    reset_cmdbuf_0();
    setup_addrgen(my_src, my_dst, tile_size, my_bytes);

    // Command buffer: IDMA copy, request VC auto-increment wrapping over the 8 IDMA VCs, advancing
    // once per transaction by default or once per packet when asked to.
    idma_setup_as_copy_cmdbuf_0(false);
    setup_ongoing_cmdbuf_0(AutoIncConfig{.req_vc = true, .req_vc_on_entire_trans = !vc_inc_per_packet});
    if (packet_bytes != 0) {
        setup_max_bytes_in_packet_cmdbuf_0(packet_bytes);
    }
    setup_wrapping_vcs_cmdbuf_0(VcRange{
        .start = CMDBUF_FIRST_IDMA_VC,
        .end = CMDBUF_FIRST_IDMA_VC + CMDBUF_NUM_IDMA_VCS - 1,
        .offset = thread_id % CMDBUF_NUM_IDMA_VCS});
    setup_trids_cmdbuf_0(CMDBUF_DEF_TRID);
    set_len_cmdbuf_0(tile_size);
}
}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_arg(args::src_addr);
    const uint32_t dst_addr = get_arg(args::dst_addr);
    const uint32_t result_addr = get_arg(args::result_addr);
    const uint32_t tile_size = get_arg(args::tile_size);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t region_bytes = get_arg(args::region_bytes);
    const uint32_t packet_bytes = get_arg(args::packet_bytes);            // 0 = hardware default
    const uint32_t vc_inc_per_packet = get_arg(args::vc_inc_per_packet);  // 0 = per transaction
    const uint32_t wait_per_tile = get_arg(args::wait_per_tile);          // 1 = one transaction in flight
    const uint32_t use_noc = get_arg(args::use_noc);                      // 1 = NOC loopback write
    const uint32_t noc_x = get_arg(args::noc_x);
    const uint32_t noc_y = get_arg(args::noc_y);
    const uint32_t test_id = get_arg(args::test_id);

    const uint32_t thread_id = get_my_thread_id();
    const uint32_t num_threads = get_num_threads();
    const uint32_t my_src = src_addr + thread_id * region_bytes;
    const uint32_t my_dst = dst_addr + thread_id * region_bytes;
    const uint64_t my_bytes = static_cast<uint64_t>(num_tiles) * tile_size;

    if (use_noc) {
        const uint64_t own_coord = (get_noc_addr(noc_x, noc_y, 0) >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
        setup_noc(my_src, my_dst, tile_size, my_bytes, packet_bytes, own_coord);
    } else {
        setup_idma(my_src, my_dst, tile_size, my_bytes, packet_bytes, vc_inc_per_packet != 0, thread_id);
    }

    // Warm-up: zero tiles, so the issue function is in the instruction cache before the timed call. With nothing in
    // flight the completion wait falls straight through.
    if (use_noc) {
        issue_noc_tiles(0, wait_per_tile);
    } else {
        issue_idma_tiles(0, wait_per_tile);
    }

    // Timed region: each thread times its own issue + completion wait; the barriers stay outside the window.
    sync_threads();
    Window w;
    {
        // Profiler zone + attributes for the shared data-movement harness (python/test_data_movement.py); compiled out
        // unless the device profiler is enabled. Each DM thread times its own issue + wait.
        DeviceZoneScopedN("RISCV0");
        w = use_noc ? issue_noc_tiles(num_tiles, wait_per_tile) : issue_idma_tiles(num_tiles, wait_per_tile);
    }  // profiler zone
    sync_threads();

    volatile uint32_t* res = uncached_u32(result_addr);
    res[RES_T_START_BASE + thread_id] = static_cast<uint32_t>(w.start);
    res[RES_T_END_BASE + thread_id] = static_cast<uint32_t>(w.end);
    if (thread_id == 0) {
        res[RES_NUM_TILES] = num_tiles;
        res[RES_TILE_SIZE] = tile_size;
        res[RES_NUM_THREADS] = num_threads;
        res[RES_PACKET_BYTES] = packet_bytes;
        res[RES_VC_INC_PER_PACKET] = vc_inc_per_packet ? 1u : 0u;
        res[RES_WAIT_PER_TILE] = wait_per_tile ? 1u : 0u;
        res[RES_USE_NOC] = use_noc ? 1u : 0u;
    }

    DeviceTimestampedData("Test id", test_id);
    DeviceTimestampedData("Number of transactions", num_tiles);
    DeviceTimestampedData("Transaction size in bytes", tile_size);
    DeviceTimestampedData("Max bytes in packet", packet_bytes);
    DeviceTimestampedData("Use NOC", use_noc);
    DeviceTimestampedData("Serialized", wait_per_tile);

    // Diagnostic: tiles whose last word is in dst now that every thread's completion has drained.
    uint32_t tiles_landed = 0;
    {
        volatile uint32_t* s = uncached_u32(my_src);
        volatile uint32_t* d = uncached_u32(my_dst);
        const uint32_t words_per_tile = tile_size / sizeof(uint32_t);
        for (uint32_t i = 0; i < num_tiles; ++i) {
            const uint32_t last = (i + 1) * words_per_tile - 1;
            tiles_landed += (d[last] == s[last]) ? 1 : 0;
        }
    }
    uncached_u32(result_addr)[RES_TILES_LANDED_BASE + thread_id] = tiles_landed;
    asm volatile("fence rw, rw" ::: "memory");
}
