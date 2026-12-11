// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Quasar tilize with the tilize_block / fast_tilize_block loop timed on the Neo wall clock.
//
// The whole input is waited for first and every row is tilized with a nonzero tile index, so the timed span holds no
// reader or writer latency. UNPACK stamps the start once the input is resident, PACK stamps the end once its
// queue has drained. Both read the same Neo's counter, so the difference is the span of the compute loop. Each
// stamp is written as {low, high, marker} to L1 at timing_l1_addr (start) and timing_l1_addr + 16 (end) for the host.

#include <cstdint>

#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace {
constexpr uint32_t kWallClockLow = 0x00800000 + 0x000000CC;    // LOCAL_REGS_BASE + DEBUG_REGS_WALL_CLOCK_0
constexpr uint32_t kWallClockHighAt = 0x00800000 + 0x000000D4;  // reading the low word latches this one
constexpr uint32_t kStampMarker = 0x71AE57A9;

inline void stamp(uint32_t l1_addr) {
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(l1_addr);
    const uint32_t low = *reinterpret_cast<volatile uint32_t*>(kWallClockLow);
    const uint32_t high = *reinterpret_cast<volatile uint32_t*>(kWallClockHighAt);
    out[0] = low;
    out[1] = high;
    out[2] = kStampMarker;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
    constexpr uint32_t per_core_block_tile_cnt = get_arg(args::per_core_block_tile_cnt);
    constexpr bool use_fast = get_arg(args::use_fast) != 0;
    constexpr uint32_t timing_l1_addr = get_arg(args::timing_l1_addr);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::out);
    if constexpr (use_fast) {
        fast_tilize_init(dfb::in, per_core_block_tile_cnt, dfb::out);
    } else {
        tilize_init(dfb::in, per_core_block_tile_cnt, dfb::out);
    }

    const uint32_t total_tiles = per_core_block_cnt * per_core_block_tile_cnt;
    dfb_in.wait_front(total_tiles);
    dfb_out.reserve_back(total_tiles);

#if defined(TRISC_UNPACK)
    stamp(timing_l1_addr);
#endif

    for (uint32_t b = 0; b < per_core_block_cnt; ++b) {
        const uint32_t tile_index = b * per_core_block_tile_cnt;
        if constexpr (use_fast) {
            fast_tilize_block(dfb::in, per_core_block_tile_cnt, dfb::out, tile_index, tile_index);
        } else {
            tilize_block(dfb::in, per_core_block_tile_cnt, dfb::out, tile_index, tile_index);
        }
    }

#if defined(TRISC_PACK)
    ckernel::wait_tdma_idle();
    ckernel::wait_sync_idle();
    stamp(timing_l1_addr + 16);
#endif

    dfb_in.pop_front(total_tiles);
    dfb_out.push_back(total_tiles);

    if constexpr (use_fast) {
        fast_tilize_uninit(dfb::in, dfb::out, per_core_block_tile_cnt);
    } else {
        tilize_uninit(dfb::in, dfb::out);
    }
}
