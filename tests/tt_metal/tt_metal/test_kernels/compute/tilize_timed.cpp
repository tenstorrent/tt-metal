// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Quasar tilize with the tilize_block / fast_tilize_block loop timed on the Neo wall clock.
//
// The whole input is waited for first and every row is tilized with a nonzero tile index, so the timed span holds no
// reader or writer latency. UNPACK stamps the start once the input is resident, PACK stamps the end once its
// queue has drained, behind a tensix_sync() so the last DEST section's pack has finished. Both read the same Neo's
// counter, so the difference is the span of the compute loop. Each stamp is written as {low, high, marker} to L1 at
// timing_l1_addr (start) and timing_l1_addr + end_stamp_offset (end) for the host; stamp_marker and end_stamp_offset
// are compile-time arguments so the host and this kernel share one definition.

#include <cstdint>

#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace {
inline void stamp(uint32_t l1_addr, uint32_t marker) {
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(l1_addr);
    // get_timestamp() on a TRISC reads the Neo wall clock: the low word, which latches the high word, then the high
    // word.
    const uint64_t now = get_timestamp();
    out[0] = static_cast<uint32_t>(now);
    out[1] = static_cast<uint32_t>(now >> 32);
    out[2] = marker;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
    constexpr uint32_t per_core_block_tile_cnt = get_arg(args::per_core_block_tile_cnt);
    constexpr bool use_fast = get_arg(args::use_fast) != 0;
    constexpr uint32_t timing_l1_addr = get_arg(args::timing_l1_addr);
    constexpr uint32_t stamp_marker = get_arg(args::stamp_marker);
    constexpr uint32_t end_stamp_offset = get_arg(args::end_stamp_offset);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::out);
    if constexpr (use_fast) {
        fast_tilize_init(dfb::in, per_core_block_tile_cnt, dfb::out);
    } else {
#if defined(TILIZE_TO_DEST)
        tilize_to_dest_init(dfb::in, per_core_block_tile_cnt);
        pack_init(dfb::out);
#else
        tilize_init(dfb::in, per_core_block_tile_cnt, dfb::out);
#endif
    }

    const uint32_t total_tiles = per_core_block_cnt * per_core_block_tile_cnt;
    dfb_in.wait_front(total_tiles);
    dfb_out.reserve_back(total_tiles);

#if defined(TRISC_UNPACK)
    stamp(timing_l1_addr, stamp_marker);
#endif

    for (uint32_t b = 0; b < per_core_block_cnt; ++b) {
        const uint32_t tile_index = b * per_core_block_tile_cnt;
        if constexpr (use_fast) {
            fast_tilize_block(dfb::in, per_core_block_tile_cnt, dfb::out, tile_index, tile_index);
        } else {
#if defined(TILIZE_TO_DEST)
            constexpr uint32_t chunk_tiles = get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>();
            for (uint32_t t = 0; t < per_core_block_tile_cnt; t += chunk_tiles) {
                const uint32_t n =
                    (per_core_block_tile_cnt - t < chunk_tiles) ? per_core_block_tile_cnt - t : chunk_tiles;
                tile_regs_acquire();
                tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
                tilize_to_dest_block(dfb::in, per_core_block_tile_cnt, tile_index + t, n);
                tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, dfb::out, tile_index + t + i);
                }
                tile_regs_release();
            }
#else
            tilize_block(dfb::in, per_core_block_tile_cnt, dfb::out, tile_index, tile_index);
#endif
        }
    }

#if defined(TRISC_PACK)
    // tensix_sync() returns once this thread's queued instructions have run, including the packer MOP's last PACRs,
    // as PROFILER_SYNC() and the end of kernel do.
    ckernel::tensix_sync();
    stamp(timing_l1_addr + end_stamp_offset, stamp_marker);
#endif

    dfb_in.pop_front(total_tiles);
    dfb_out.push_back(total_tiles);

    if constexpr (use_fast) {
        fast_tilize_uninit(dfb::in, dfb::out, per_core_block_tile_cnt);
    } else {
        tilize_uninit(dfb::in, dfb::out);
    }
}
