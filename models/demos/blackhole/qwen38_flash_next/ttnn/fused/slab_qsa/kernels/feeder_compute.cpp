// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Feeder, compute: tilizes [v | k] rows, packing V tiles in [key tile][dim] and K tiles in [dim][key tile] order.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "attn_common.h"
void kernel_main() {
    CircularBuffer ctl(cb_ctl), rm(cb_rm), tiles(cb_tiles);
    compute_kernel_hw_startup(cb_rm, cb_rm, cb_tiles);
    ctl.wait_front(1);
    const uint32_t count = ctl.read_tile_value(0, 0);
    constexpr uint32_t width = 2 * DIM_TILES;
    tilize_init(cb_rm, width, cb_tiles);
    for (uint32_t c = 0; c < count; ++c) {
        rm.wait_front(KV_TILES);
        tiles.reserve_back(KV_TILES);
        for (uint32_t j = 0; j < CHUNK_TILES; ++j) {
            // tilize_block with an output index per tile
            UNPACK((llk_unpack_tilize_block(cb_rm, width, j * width)));
            for (uint32_t t = 0; t < width; ++t) {
                const uint32_t out =
                    t < DIM_TILES ? j * DIM_TILES + t : CHUNK_TILES * DIM_TILES + (t - DIM_TILES) * CHUNK_TILES + j;
                MATH((llk_math_wait_for_dest_available()));
                PACK((llk_packer_wait_for_math_done()));
                MATH((tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>()));
                MATH((tile_regs_return<DstClient::MATH, DstClient::UNPACK>()));
                MATH((llk_math_eltwise_unary_datacopy<
                      DataCopyType::A2D,
                      DST_ACCUM_MODE,
                      BroadcastType::NONE,
                      UnpackToDestEn>(0, cb_rm)));
                PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(0, cb_tiles, out)));
                MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
                PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
            }
        }
        tiles.push_back(KV_TILES);
        rm.pop_front(KV_TILES);
    }
}
