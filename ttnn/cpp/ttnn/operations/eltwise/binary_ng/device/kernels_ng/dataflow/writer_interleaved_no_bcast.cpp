// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#if ROTATE_START_BANK
#include "ttnn/operations/eltwise/binary_ng/device/kernels_ng/dataflow/bank_rotation.hpp"
#endif
#if COL_GROUP_B
#include "ttnn/operations/eltwise/binary_ng/device/kernels_ng/dataflow/col_group_walk.hpp"
#endif

void kernel_main() {
    const uint32_t start_tile_id = get_arg(args::start_tile_id);
    const uint32_t dst_num_tiles = get_arg(args::dst_num_tiles);
    const uint32_t dst_shard_width = get_arg(args::dst_shard_width);
    const uint32_t D = get_arg(args::D);
    const uint32_t N = get_arg(args::N);
    const uint32_t C = get_arg(args::C);
    const uint32_t Ht = get_arg(args::Ht);
    const uint32_t Wt = get_arg(args::Wt);
    const uint32_t cND = get_arg(args::cND);  // collapsed dims > 5

    constexpr uint32_t onetile = 1;

    Noc noc;
    DataflowBuffer dfb_dst(dfb::out);

#if DST_SHARDED
    // The compute kernel packs a natively sharded output straight into its shard. Quasar's kernel exit waits for
    // every DFB to drain, so pop what it pushed there; elsewhere the extra handshake only costs time.
#ifdef ARCH_QUASAR
    dfb_dst.wait_front(dst_num_tiles);
    dfb_dst.pop_front(dst_num_tiles);
#endif
#else
    const uint32_t dst_tile_bytes = dfb_dst.get_entry_size();
    const auto dst = TensorAccessor(tensor::dst);

#if ROTATE_START_BANK
    visit_rotated_tile_ranges(start_tile_id, dst_num_tiles, [&](uint32_t range_start, uint32_t range_tiles) {
        for (uint32_t i = 0; i < range_tiles; ++i) {
            dfb_dst.wait_front(onetile);
            noc.async_write(dfb_dst, dst, dst_tile_bytes, {}, {.page_id = range_start + i});
            noc.async_write_barrier();
            dfb_dst.pop_front(onetile);
        }
    });
#else
    constexpr bool has_sharding = get_arg(args::has_sharding) == 1;
    const uint32_t HtWt = Ht * Wt;

    const uint32_t tiles_per_n = C * HtWt;
    const uint32_t tiles_per_d = N * tiles_per_n;
    const uint32_t tiles_per_nd = D * tiles_per_d;
    const uint32_t offset_nd = start_tile_id % tiles_per_nd;
    const uint32_t offset_d = offset_nd % tiles_per_d;
    const uint32_t offset_n = offset_d % tiles_per_n;
    const uint32_t offset_c = offset_n % HtWt;
    uint32_t start_nd = start_tile_id / tiles_per_nd;
    uint32_t start_d = offset_nd / tiles_per_d;
    uint32_t start_n = offset_d / tiles_per_n;
    uint32_t start_c = offset_n / HtWt;
    uint32_t start_th = offset_c / Wt;
    uint32_t start_tw = offset_c % Wt;
    uint32_t end_tw = has_sharding ? start_tw + dst_shard_width : Wt;

#if COL_GROUP_B
    // Same column-group order as the reader; 0 = page order.
    const uint32_t group = get_arg(args::col_group);
    if (group != 0) {
        uint32_t channel_base = start_tile_id / HtWt * HtWt;
        ColGroupWalk walk(start_tile_id % HtWt, Ht, Wt, group);
        for (uint32_t i = 0; i < dst_num_tiles; ++i) {
            dfb_dst.wait_front(onetile);
            noc.async_write(dfb_dst, dst, dst_tile_bytes, {}, {.page_id = channel_base + walk.th * Wt + walk.tw()});
            // Full barrier per tile: with many writes in flight, cores far from DRAM fall behind.
            noc.async_write_barrier();
            dfb_dst.pop_front(onetile);
            if (walk.next()) {
                channel_base += HtWt;
            }
        }
        return;
    }
#endif
    uint32_t num_tiles_written = 0;
    uint32_t dst_tile_offset = start_tile_id;

    for (uint32_t nd = start_nd; nd < cND && num_tiles_written < dst_num_tiles; ++nd, start_d = 0) {
        for (uint32_t d = start_d; d < D && num_tiles_written < dst_num_tiles; ++d, start_n = 0) {
            for (uint32_t n = start_n; n < N && num_tiles_written < dst_num_tiles; ++n, start_c = 0) {
                for (uint32_t c = start_c; c < C && num_tiles_written < dst_num_tiles; ++c, start_th = 0) {
                    for (uint32_t th = start_th; th < Ht && num_tiles_written < dst_num_tiles; ++th) {
                        for (uint32_t tw = start_tw; tw < end_tw && num_tiles_written < dst_num_tiles;
                             ++tw, ++num_tiles_written) {
#if !DST_SHARDED
                            //  write a tile to dst, since the dst shape is full, the tile offset simply grows linearly
                            dfb_dst.wait_front(onetile);
                            noc.async_write(
                                dfb_dst, dst, dst_tile_bytes, {}, {.page_id = dst_tile_offset + num_tiles_written});
                            noc.async_write_barrier();
                            dfb_dst.pop_front(onetile);
#endif
                        }
                        if constexpr (has_sharding) {
                            // adjust the output tile offset since we had to skip parts of the row
                            dst_tile_offset += (Wt - dst_shard_width);
                        } else {
                            // otherwise, next row of tiles should start at the first column
                            start_tw = 0;
                        }
                    }
                }
            }
        }
    }
#endif
#endif
}
