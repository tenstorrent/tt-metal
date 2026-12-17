// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar IDMA bandwidth / latency sweep kernel (test ids 913-917, 919-921).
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
//   - NOC mode (use_noc = 1): noc_async_write of each tile to this core's own L1 (noc_x/noc_y,
//     loopback), noc_async_write_barrier as the wait. The IDMA command buffer and address
//     generator are untouched; packet_bytes > 0 only overrides MAX_BYTES_IN_PACKET of the write
//     command buffer.
//   - wait_per_tile = 1 waits for every transaction to complete before issuing the next one
//     (one transaction in flight: latency-bound); 0 issues all tiles, then waits once
//     (pipelined: throughput-bound).
//
// Timing: all threads meet at a barrier, thread 0 reads rdcycle, every thread issues its tiles
// and waits for completion, all threads meet at a second barrier and thread 0 reads rdcycle
// again. Thread 0 publishes the cycle count and the sweep parameters in the host-provided result
// buffer through the uncached L1 alias. The host computes bandwidth as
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
constexpr uint32_t RES_CYCLES = 0;
constexpr uint32_t RES_NUM_TILES = 1;
constexpr uint32_t RES_TILE_SIZE = 2;
constexpr uint32_t RES_NUM_THREADS = 3;
constexpr uint32_t RES_PACKET_BYTES = 4;
constexpr uint32_t RES_VC_INC_PER_PACKET = 5;
constexpr uint32_t RES_WAIT_PER_TILE = 6;
constexpr uint32_t RES_USE_NOC = 7;
constexpr uint32_t RES_TILES_LANDED_BASE = 8;  // one word per thread (up to 8)

inline volatile uint32_t* uncached_u32(uint32_t l1_addr) {
    return reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(l1_addr + MEM_L1_UNCACHED_BASE));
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
    reset_addrgen_0();

    // Address generator: continuous src and dst, one tile per push.
    setup_src_base_start_addrgen_0(my_src);
    setup_src_inner_loop_addrgen_0(tile_size, my_bytes + 1);
    setup_dest_base_start_addrgen_0(my_dst);
    setup_dest_inner_loop_addrgen_0(tile_size, my_bytes + 1);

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

    const uint32_t thread_id = get_my_thread_id();
    const uint32_t num_threads = get_num_threads();
    const uint32_t my_src = src_addr + thread_id * region_bytes;
    const uint32_t my_dst = dst_addr + thread_id * region_bytes;
    const uint64_t my_bytes = static_cast<uint64_t>(num_tiles) * tile_size;

    if (use_noc) {
        // The firmware has already set up the NOC write command buffer; only override the packet size.
        if (packet_bytes != 0) {
            setup_max_bytes_in_packet_cmdbuf_0(packet_bytes);
        }
    } else {
        setup_idma(my_src, my_dst, tile_size, my_bytes, packet_bytes, vc_inc_per_packet != 0, thread_id);
    }

    // Timed region: all threads start together, thread 0 takes the timestamps.
    sync_threads();
    uint64_t t_start = 0;
    if (thread_id == 0) {
        t_start = get_timestamp();
    }

    if (use_noc) {
        const uint64_t dst_noc_base = get_noc_addr(noc_x, noc_y, my_dst);
        for (uint32_t i = 0; i < num_tiles; ++i) {
            const uint32_t off = i * tile_size;
            noc_async_write(my_src + off, dst_noc_base + off, tile_size);
            if (wait_per_tile) {
                noc_async_write_barrier();
            }
        }
        noc_async_write_barrier();
    } else {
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
    }

    sync_threads();
    if (thread_id == 0) {
        const uint64_t t_end = get_timestamp();
        volatile uint32_t* res = uncached_u32(result_addr);
        res[RES_CYCLES] = static_cast<uint32_t>(t_end - t_start);
        res[RES_NUM_TILES] = num_tiles;
        res[RES_TILE_SIZE] = tile_size;
        res[RES_NUM_THREADS] = num_threads;
        res[RES_PACKET_BYTES] = packet_bytes;
        res[RES_VC_INC_PER_PACKET] = vc_inc_per_packet ? 1u : 0u;
        res[RES_WAIT_PER_TILE] = wait_per_tile ? 1u : 0u;
        res[RES_USE_NOC] = use_noc ? 1u : 0u;
    }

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
