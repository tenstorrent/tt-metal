// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One multicast phase of mcast_writer.cpp as a function: a producer core multicasts its `num_tiles` packed tiles from
// `src_cb` into the consumers' `dst_cb` at a tile offset, raises each consumer's semaphore `semaphore_id` by one,
// optionally writes the same tiles to a TILE tensor and one extra CB stream to another tensor.  Runtime args from
// `first_arg`: 0 dst tile offset, 1-4 NoC x0 y0 x1 y1, 5-7 tiles tensor (addr, first, stride), 8-12 extra stream (addr,
// count, first, stride, batch).  mcast_writer.cpp runs one phase; gr_recip_last's mcast_writer3.cpp three in sequence.

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "gr_stamps.h"
#include "gr_rows.h"

#ifdef GR_LIVE_ROWS
// Verify rows (GR_LIVE_ROWS valid rows of the 32-row tile): the rows past them are overwritten with zeros in the L1
// tile before it is written, so the output page keeps the 32-row contract (dead rows exact zeros) although the program
// computed only the live rows. GR_LIVE_ZERO_CB is a CB of a core-local zero tile (>= 1024 B). A BF16 tile: face 0 =
// rows 0..15 of columns 0..15 (32 B a row) at byte 0, face 1 at byte 512, faces 2 and 3 (rows 16..31) at 1024.
FORCE_INLINE void zero_dead_rows(uint32_t tile_addr) {
    constexpr uint32_t face = 512, live = GR_LIVE_ROWS * 32;
    const Noc noc;
    DataflowBuffer zero(GR_LIVE_ZERO_CB);
    UnicastEndpoint self;
    const uint32_t x = my_x[noc.get_noc_id()], y = my_y[noc.get_noc_id()];
    noc.async_write(zero, self, face - live, {}, {.noc_x = x, .noc_y = y, .addr = tile_addr + live});
    noc.async_write(zero, self, face - live, {}, {.noc_x = x, .noc_y = y, .addr = tile_addr + face + live});
    noc.async_write(zero, self, 2 * face, {}, {.noc_x = x, .noc_y = y, .addr = tile_addr + 2 * face});
    noc.async_write_barrier();
}
#endif

template <
    uint32_t src_cb,
    uint32_t dst_cb,
    uint32_t num_tiles,
    uint32_t write_tiles,
    uint32_t extra_cb,
    uint32_t semaphore_id,
    bool row0 = false,
    typename TilesArgs,
    typename ExtraArgs>
FORCE_INLINE void mcast_phase(const TilesArgs& tiles_args, const ExtraArgs& extra_args, uint32_t first_arg) {
    const uint32_t dst_tile_offset = get_arg_val<uint32_t>(first_arg + 0);
    const uint32_t x0 = get_arg_val<uint32_t>(first_arg + 1);
    const uint32_t y0 = get_arg_val<uint32_t>(first_arg + 2);
    const uint32_t x1 = get_arg_val<uint32_t>(first_arg + 3);
    const uint32_t y1 = get_arg_val<uint32_t>(first_arg + 4);
    const uint32_t num_dests = (x1 - x0 + 1) * (y1 - y0 + 1);
#ifdef GR_MCAST_DST_TILE
    // the destination CB's tile size: the u row's 16 x 32 tiles sit in 16 x 32-sized source pages
    const uint32_t tile_bytes = get_tile_size(dst_cb);
#else
    const uint32_t tile_bytes = get_tile_size(src_cb);
#endif

    const Noc noc;
    DataflowBuffer src(src_cb);
    DataflowBuffer dst(dst_cb);
    Semaphore<> landed(semaphore_id);

    src.wait_front(num_tiles);
    GRS_MARK();
    const uint32_t src_addr = src.get_read_ptr();
    const uint32_t dst_addr =
        dst.get_write_ptr() +
        dst_tile_offset * tile_bytes;  // the CB sits at one address on every core that declares it
    MulticastEndpoint consumers;
    constexpr bool from_far_corner = noc_index != 0;  // NOC_1: start at the bottom-right corner
    [[maybe_unused]] auto multicast = [&](uint32_t offset, uint32_t bytes) {
        noc.async_write_barrier();
        noc.async_write_multicast(
            CoreLocalMem<uint32_t>(src_addr + offset),
            consumers,
            bytes,
            num_dests,
            {},
            {.noc_x_start = from_far_corner ? x1 : x0,
             .noc_y_start = from_far_corner ? y1 : y0,
             .noc_x_end = from_far_corner ? x0 : x1,
             .noc_y_end = from_far_corner ? y0 : y1,
             .addr = dst_addr + offset});
    };
    if constexpr (row0) {
#ifdef GR_U_STAGE_CB
        // only row 0 of each tile carries data: packed into the stage CB (2 pieces per tile), one multicast into the
        // receivers' stage CB at the tile offset's packed position; the receivers scatter it into their tiles
        const uint32_t packed = 2 * gr_rows::row_bytes(tile_bytes);
        const uint32_t stage = get_write_ptr(GR_U_STAGE_CB);
        gr_rows::compact(src_addr, stage, num_tiles, tile_bytes);
        noc.async_write_barrier();
        noc.async_write_multicast(
            CoreLocalMem<uint32_t>(stage),
            consumers,
            num_tiles * packed,
            num_dests,
            {},
            {.noc_x_start = from_far_corner ? x1 : x0,
             .noc_y_start = from_far_corner ? y1 : y0,
             .noc_x_end = from_far_corner ? x0 : x1,
             .noc_y_end = from_far_corner ? y0 : y1,
             .addr = stage + dst_tile_offset * packed});
#else
        // only row 0 of each tile carries data: its two pieces, row 0 of faces 0 and 1
        const uint32_t face_bytes = tile_bytes / 4;
        const uint32_t row_bytes = face_bytes / 16;
        for (uint32_t t = 0; t < num_tiles; ++t) {
            multicast(t * tile_bytes, row_bytes);
            multicast(t * tile_bytes + face_bytes, row_bytes);
        }
#endif
    } else {
#ifdef GR_PACKED_DST
        // only the valid rows carry data: their two pieces land packed, 2 x row bytes per tile, at the tile offset's
        // packed position (the packed partials of gr_fold's transport)
        static_assert(num_tiles == 1, "packed destinations take one tile per producer");
        const uint32_t face_bytes = tile_bytes / 4;
        const uint32_t row_bytes = gr_rows::row_bytes(tile_bytes);
        const uint32_t packed_dst = dst.get_write_ptr() + dst_tile_offset * 2 * row_bytes;
#ifdef GR_PACKED_UNICAST
        // one destination core: two unicast writes (a small multicast costs ~3 unicasts)
        for (uint32_t p = 0; p < 2; ++p) {
            noc_async_write(src_addr + p * face_bytes, get_noc_addr(x0, y0, packed_dst + p * row_bytes), row_bytes);
        }
#else
        for (uint32_t p = 0; p < 2; ++p) {
            noc.async_write_barrier();
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(src_addr + p * face_bytes),
                consumers,
                row_bytes,
                num_dests,
                {},
                {.noc_x_start = from_far_corner ? x1 : x0,
                 .noc_y_start = from_far_corner ? y1 : y0,
                 .noc_x_end = from_far_corner ? x0 : x1,
                 .noc_y_end = from_far_corner ? y0 : y1,
                 .addr = packed_dst + p * row_bytes});
        }
#endif
#else
#ifdef GR_SINGLE_UNICAST
        if (num_dests == 1) {  // one destination core: a unicast write (a small multicast costs ~3 unicasts)
            noc_async_write(src_addr, get_noc_addr(x0, y0, dst_addr), num_tiles * tile_bytes);
        } else
#endif
        {
            multicast(0, num_tiles * tile_bytes);
        }
#endif
    }
    noc.async_write_barrier();
    GRS_MARK();
    for (uint32_t x = x0; x <= x1; ++x) {
        for (uint32_t y = y0; y <= y1; ++y) {
            landed.up(noc, x, y, 1);
        }
    }
    if constexpr (write_tiles) {
        const auto tiles = TensorAccessor(tiles_args, get_arg_val<uint32_t>(first_arg + 5));
        const uint32_t first = get_arg_val<uint32_t>(first_arg + 6);
        const uint32_t stride = get_arg_val<uint32_t>(first_arg + 7);
        for (uint32_t t = 0; t < num_tiles; ++t) {
            noc.async_write(src, tiles, tile_bytes, {.offset_bytes = t * tile_bytes}, {.page_id = first + t * stride});
        }
        noc.async_write_barrier();
    }
    src.pop_front(num_tiles);
    if constexpr (extra_cb != 0xFF) {
        const auto extra = TensorAccessor(extra_args, get_arg_val<uint32_t>(first_arg + 8));
        const uint32_t count = get_arg_val<uint32_t>(first_arg + 9);
        const uint32_t first = get_arg_val<uint32_t>(first_arg + 10);
        const uint32_t stride = get_arg_val<uint32_t>(first_arg + 11);
        const uint32_t batch = get_arg_val<uint32_t>(first_arg + 12);
        DataflowBuffer extra_stream(extra_cb);
        const uint32_t extra_bytes = get_tile_size(extra_cb);
        for (uint32_t done = 0; done < count; done += batch) {
            extra_stream.wait_front(batch);
#ifdef GR_LIVE_ROWS
            for (uint32_t t = 0; t < batch; ++t) {
                zero_dead_rows(extra_stream.get_read_ptr() + t * extra_bytes);
            }
#endif
#ifdef GR_ZERO_OUT
            for (uint32_t t = 0; t < batch; ++t) {
                gr_rows::zero_pad_rows(extra_stream.get_read_ptr() + t * extra_bytes, extra_bytes);
            }
            noc_async_read_barrier();
#endif
            for (uint32_t t = 0; t < batch; ++t) {
                noc.async_write(
                    extra_stream,
                    extra,
                    extra_bytes,
                    {.offset_bytes = t * extra_bytes},
                    {.page_id = first + (done + t) * stride});
            }
            noc.async_write_barrier();
            extra_stream.pop_front(batch);
        }
    }
    noc.async_atomic_barrier();
    GRS_MARK();
}
