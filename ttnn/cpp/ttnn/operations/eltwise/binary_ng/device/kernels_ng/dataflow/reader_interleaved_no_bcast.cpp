// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_tile_id = get_arg_val<uint32_t>(1);
    const uint32_t src_num_tiles = get_arg_val<uint32_t>(2);
    const uint32_t dst_num_tiles = get_arg_val<uint32_t>(3);
    const uint32_t dst_shard_width = get_arg_val<uint32_t>(4);
    const uint32_t nD_stride = get_arg_val<uint32_t>(5);
    const uint32_t d_stride = get_arg_val<uint32_t>(6);
    const uint32_t n_stride = get_arg_val<uint32_t>(7);
    const uint32_t c_stride = get_arg_val<uint32_t>(8);
    const uint32_t D = get_arg_val<uint32_t>(9);
    const uint32_t N = get_arg_val<uint32_t>(10);
    const uint32_t C = get_arg_val<uint32_t>(11);
    const uint32_t Ht = get_arg_val<uint32_t>(12);
    const uint32_t Wt = get_arg_val<uint32_t>(13);
    const uint32_t cND = get_arg_val<uint32_t>(14);  // collapsed dims > 5
    const uint32_t src_addr_b = get_arg_val<uint32_t>(15);
    const uint32_t nD_stride_b = get_arg_val<uint32_t>(16);
    const uint32_t d_stride_b = get_arg_val<uint32_t>(17);
    const uint32_t n_stride_b = get_arg_val<uint32_t>(18);
    const uint32_t c_stride_b = get_arg_val<uint32_t>(19);
    const uint32_t src_num_tiles_b = get_arg_val<uint32_t>(20);

    constexpr auto cb_id_src = tt::CBIndex::c_0;
    constexpr auto cb_id_src_b = tt::CBIndex::c_1;

    constexpr auto src_args = TensorAccessorArgs<0, 0>();
    [[maybe_unused]] constexpr auto src_b_args =
        TensorAccessorArgs<src_args.next_compile_time_args_offset(), src_args.next_common_runtime_args_offset()>();

    Noc noc;
    DataflowBuffer dfb_src(cb_id_src);
    DataflowBuffer dfb_src_b(cb_id_src_b);

#if SRC_SHARDED
    dfb_src.reserve_back(src_num_tiles);
    dfb_src.push_back(src_num_tiles);
#else
    const uint32_t src_tile_bytes = dfb_src.get_entry_size();
    const auto src = TensorAccessor(src_args, src_addr);
#endif
#if SRC_SHARDED_B
    dfb_src_b.reserve_back(src_num_tiles_b);
    dfb_src_b.push_back(src_num_tiles_b);
#else
    const uint32_t src_tile_bytes_b = dfb_src_b.get_entry_size();
    const auto src_b = TensorAccessor(src_b_args, src_addr_b);
#endif
#if !SRC_SHARDED || !SRC_SHARDED_B
    constexpr uint32_t onetile = 1;
    constexpr bool has_sharding = get_compile_time_arg_val(src_b_args.next_compile_time_args_offset()) == 1;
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

    // this is the INPUT tile offset
    uint32_t tile_offset =
        start_nd * nD_stride + start_d * d_stride + start_n * n_stride + start_c * c_stride + start_th * Wt;
    uint32_t next_c_shift = c_stride - HtWt;
    uint32_t next_n_shift = n_stride - c_stride * C;
    uint32_t next_d_shift = d_stride - n_stride * N;
    uint32_t next_nd_shift = nD_stride - d_stride * D;

    uint32_t tile_offset_b =
        start_nd * nD_stride_b + start_d * d_stride_b + start_n * n_stride_b + start_c * c_stride_b + start_th * Wt;
    uint32_t next_c_shift_b = c_stride_b - HtWt;
    uint32_t next_n_shift_b = n_stride_b - c_stride_b * C;
    uint32_t next_d_shift_b = d_stride_b - n_stride_b * N;
    uint32_t next_nd_shift_b = nD_stride_b - d_stride_b * D;

#if defined(BLOCK_TILES) && (BLOCK_TILES > 1) && !SRC_SHARDED && !SRC_SHARDED_B
    const bool flat_ab = !has_sharding && (tile_offset + start_tw == start_tile_id) &&
                         (tile_offset_b + start_tw == start_tile_id) && (C == 1 || next_c_shift == 0) &&
                         (N == 1 || next_n_shift == 0) && (D == 1 || next_d_shift == 0) &&
                         (cND == 1 || next_nd_shift == 0) && (C == 1 || next_c_shift_b == 0) &&
                         (N == 1 || next_n_shift_b == 0) && (D == 1 || next_d_shift_b == 0) &&
                         (cND == 1 || next_nd_shift_b == 0);
    if (flat_ab) {
        uint32_t tid = start_tile_id;
        uint32_t rem = dst_num_tiles;
        while (rem > 0) {
            uint32_t blk = rem < BLOCK_TILES ? rem : BLOCK_TILES;
            dfb_src.reserve_back(blk);
            dfb_src_b.reserve_back(blk);
            uint32_t off_a = 0;
            uint32_t off_b = 0;
            for (uint32_t i = 0; i < blk; ++i) {
                noc.async_read(src, dfb_src, src_tile_bytes, {.page_id = tid + i}, {.offset_bytes = off_a});
                noc.async_read(src_b, dfb_src_b, src_tile_bytes_b, {.page_id = tid + i}, {.offset_bytes = off_b});
                off_a += src_tile_bytes;
                off_b += src_tile_bytes_b;
            }
            noc.async_read_barrier();
            dfb_src.push_back(blk);
            dfb_src_b.push_back(blk);
            tid += blk;
            rem -= blk;
        }
        return;
    }

    uint32_t pids_a[BLOCK_TILES];
    uint32_t pids_b[BLOCK_TILES];
    uint32_t blk_cnt = 0;
    auto flush_blk = [&]() {
        if (blk_cnt == 0) {
            return;
        }
        dfb_src.reserve_back(blk_cnt);
        dfb_src_b.reserve_back(blk_cnt);
        uint32_t off_a = 0;
        uint32_t off_b = 0;
        for (uint32_t i = 0; i < blk_cnt; ++i) {
            noc.async_read(src, dfb_src, src_tile_bytes, {.page_id = pids_a[i]}, {.offset_bytes = off_a});
            noc.async_read(src_b, dfb_src_b, src_tile_bytes_b, {.page_id = pids_b[i]}, {.offset_bytes = off_b});
            off_a += src_tile_bytes;
            off_b += src_tile_bytes_b;
        }
        noc.async_read_barrier();
        dfb_src.push_back(blk_cnt);
        dfb_src_b.push_back(blk_cnt);
        blk_cnt = 0;
    };

    uint32_t num_tiles_read = 0;
    for (uint32_t nd = start_nd; nd < cND && num_tiles_read < dst_num_tiles; ++nd, start_d = 0) {
        for (uint32_t d = start_d; d < D && num_tiles_read < dst_num_tiles; ++d, start_n = 0) {
            for (uint32_t n = start_n; n < N && num_tiles_read < dst_num_tiles; ++n, start_c = 0) {
                for (uint32_t c = start_c; c < C && num_tiles_read < dst_num_tiles; ++c, start_th = 0) {
                    for (uint32_t th = start_th; th < Ht && num_tiles_read < dst_num_tiles; ++th) {
                        for (uint32_t tw = start_tw; tw < end_tw && num_tiles_read < dst_num_tiles;
                             ++tw, ++num_tiles_read) {
                            pids_a[blk_cnt] = tile_offset + tw;
                            pids_b[blk_cnt] = tile_offset_b + tw;
                            if (++blk_cnt == BLOCK_TILES) {
                                flush_blk();
                            }
                        }
                        if constexpr (!has_sharding) {
                            start_tw = 0;
                        }
                        tile_offset += Wt;
                        tile_offset_b += Wt;
                    }
                    tile_offset += next_c_shift;
                    tile_offset_b += next_c_shift_b;
                }
                tile_offset += next_n_shift;
                tile_offset_b += next_n_shift_b;
            }
            tile_offset += next_d_shift;
            tile_offset_b += next_d_shift_b;
        }
        tile_offset += next_nd_shift;
        tile_offset_b += next_nd_shift_b;
    }
    flush_blk();
#else
    uint32_t num_tiles_read = 0;
    for (uint32_t nd = start_nd; nd < cND && num_tiles_read < dst_num_tiles; ++nd, start_d = 0) {
        for (uint32_t d = start_d; d < D && num_tiles_read < dst_num_tiles; ++d, start_n = 0) {
            for (uint32_t n = start_n; n < N && num_tiles_read < dst_num_tiles; ++n, start_c = 0) {
                for (uint32_t c = start_c; c < C && num_tiles_read < dst_num_tiles; ++c, start_th = 0) {
                    for (uint32_t th = start_th; th < Ht && num_tiles_read < dst_num_tiles; ++th) {
                        for (uint32_t tw = start_tw; tw < end_tw && num_tiles_read < dst_num_tiles;
                             ++tw, ++num_tiles_read) {
#if !SRC_SHARDED
                            dfb_src.reserve_back(onetile);
                            noc.async_read(
                                src, dfb_src, src_tile_bytes, {.page_id = tile_offset + tw}, {.offset_bytes = 0});
#endif
#if !SRC_SHARDED_B
                            // read a tile from src_b
                            dfb_src_b.reserve_back(onetile);
                            noc.async_read(
                                src_b,
                                dfb_src_b,
                                src_tile_bytes_b,
                                {.page_id = tile_offset_b + tw},
                                {.offset_bytes = 0});
#endif
#if !SRC_SHARDED || !SRC_SHARDED_B
                            noc.async_read_barrier();
#endif
#if !SRC_SHARDED
                            dfb_src.push_back(onetile);
#endif
#if !SRC_SHARDED_B
                            dfb_src_b.push_back(onetile);
#endif
                        }
                        if constexpr (!has_sharding) {
                            // next row of tiles should start at the first column
                            start_tw = 0;
                        }
                        tile_offset += Wt;
                        tile_offset_b += Wt;
                    }
                    tile_offset += next_c_shift;
                    tile_offset_b += next_c_shift_b;
                }
                tile_offset += next_n_shift;
                tile_offset_b += next_n_shift_b;
            }
            tile_offset += next_d_shift;
            tile_offset_b += next_d_shift_b;
        }
        tile_offset += next_nd_shift;
        tile_offset_b += next_nd_shift_b;
    }
#endif
#endif
}
