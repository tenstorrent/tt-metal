// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// compressed_rows_write (data movement only, one core): row b of the rotated pooled-key tiles [32, 128] -> row
// index_b of the compressed cache [1, 1, H, 128] TILE, for b < blocks; -0.0 is written as +0.0 (the one-hot pick's
// zero rule). A row is placed in the staging tiles at its destination row, so each 32-byte write has the same address
// mod 64 in L1 and DRAM.
// CB 0: the rotated tiles; CB 1: staging tiles (+64 B so the base can be aligned); CB 2: index scratch.
// Compile-time args: 0 blocks (1 or 2), TensorAccessorArgs rotated, cache, index 0, index 1.
// Runtime args: 0 rotated, 1 cache, 2 index 0, 3 index 1 addresses.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "tile_rows.h"

using tile_rows::chunk_offset;
using tile_rows::copy_tile_row;
using tile_rows::half_row_bytes;
using tile_rows::tile_bytes;

void kernel_main() {
    constexpr uint32_t blocks = get_compile_time_arg_val(0);
    constexpr uint32_t head_tiles = 4, cb_rotated = 0, cb_stage = 1, cb_index = 2, index_stride = 64;
    constexpr auto rotated_args = TensorAccessorArgs<1>();
    constexpr auto cache_args = TensorAccessorArgs<rotated_args.next_compile_time_args_offset()>();
    constexpr auto index0_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto index1_args = TensorAccessorArgs<index0_args.next_compile_time_args_offset()>();
    const auto rotated = TensorAccessor(rotated_args, get_arg_val<uint32_t>(0));
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(1));
    const auto index0 = TensorAccessor(index0_args, get_arg_val<uint32_t>(2));
    const auto index1 = TensorAccessor(index1_args, get_arg_val<uint32_t>(3));
    const Noc noc;

    CircularBuffer(cb_rotated).reserve_back(head_tiles);
    CircularBuffer(cb_stage).reserve_back(1);
    CircularBuffer(cb_index).reserve_back(1);
    // reserved once and never pushed: scratch at fixed offsets
    const uint32_t rotated_l1 = CircularBuffer(cb_rotated).get_write_ptr();
    const uint32_t stage_l1 = (CircularBuffer(cb_stage).get_write_ptr() + 63) & ~uint32_t{63};
    const uint32_t index_l1 = (CircularBuffer(cb_index).get_write_ptr() + 63) & ~uint32_t{63};
    for (uint32_t c = 0; c < head_tiles; ++c) {
        noc.async_read(rotated, CoreLocalMem<uint32_t>(rotated_l1 + c * tile_bytes), tile_bytes, {.page_id = c}, {});
    }
    noc.async_read(index0, CoreLocalMem<uint32_t>(index_l1), 4, {.page_id = 0}, {});
    if constexpr (blocks > 1) {
        noc.async_read(index1, CoreLocalMem<uint32_t>(index_l1 + index_stride), 4, {.page_id = 0}, {});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t b = 0; b < blocks; ++b) {
        const uint32_t row = CoreLocalMem<volatile uint32_t>(index_l1 + b * index_stride)[0];
        const uint32_t tile_row = row >> 5, r = row & 31;
        for (uint32_t c = 0; c < head_tiles; ++c) {
            const uint32_t stage_tile = stage_l1 + c * tile_bytes;
            copy_tile_row(rotated_l1 + c * tile_bytes, b, stage_tile, r, true);
            for (uint32_t half = 0; half < 2; ++half) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(stage_tile + chunk_offset(r, half)),
                    cache,
                    half_row_bytes,
                    {},
                    {.page_id = tile_row * head_tiles + c, .offset_bytes = chunk_offset(r, half)});
            }
        }
        noc.async_write_barrier();
    }
}
