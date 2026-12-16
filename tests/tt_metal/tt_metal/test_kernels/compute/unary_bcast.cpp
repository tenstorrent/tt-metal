// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
// Host `defines` (e.g. BCAST_DIM) are emitted into defines_generated.h by the JIT; chlkc prolog includes it
// before this file on some paths. Pull it here when missing so template args see the macro (-I.. is the kernel out
// dir).
#ifndef BCAST_DIM
#include "defines_generated.h"
#endif
#include "api/compute/bcast.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
    constexpr uint32_t per_core_block_dim = get_arg(args::per_core_block_dim);
    constexpr uint32_t tiles_per_section = get_arg(args::tiles_per_section);
    static_assert(
        per_core_block_dim % tiles_per_section == 0, "per_core_block_dim must be a multiple of tiles_per_section");
    DataflowBuffer dfb_src(dfb::src);
    DataflowBuffer dfb_dst(dfb::dst);
    const uint32_t icb = dfb_src.get_id();
    const uint32_t ocb = dfb_dst.get_id();

    compute_kernel_hw_startup(icb, ocb);
    unary_bcast_init<BCAST_DIM>(icb);

    for (uint32_t block_index = 0; block_index < per_core_block_cnt; block_index++) {
        for (uint32_t tile_index = 0; tile_index < per_core_block_dim; tile_index += tiles_per_section) {
            dfb_src.wait_front(tiles_per_section);
            dfb_dst.reserve_back(tiles_per_section);
            tile_regs_acquire();
            for (uint32_t t = 0; t < tiles_per_section; ++t) {
                unary_bcast<BCAST_DIM>(icb, t, tile_index + t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < tiles_per_section; ++t) {
                pack_tile(tile_index + t, ocb);
            }
            tile_regs_release();
            dfb_src.pop_front(tiles_per_section);
            dfb_dst.push_back(tiles_per_section);
        }
    }
}
