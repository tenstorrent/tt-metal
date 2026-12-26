// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The verify pass's position scalars on one core, from P (uint32 [1,1,1,1]): the KV block start P & ~31, the compressed
// block indices P / 4 + i (int32 [1], i < count), the pool select, block P % 4 of the four selects the verify
// constants derived once with the pass derive's own one-hot matmul ([1,4,32,64] bf16), and the selection bound
// min(max((P + rows) / 4, 1), blocks) (uint32 [1,1,1,1]: the complete blocks of the last verify row, the score's and
// the block top-k's on-device search length). derive.cpp's staging and scalar writes; no compute kernel.
// Compile-time args: 0 count (1 or 2), 1 kv_block_start_mask, 2 tiles per select, 3 cb_stage, 4 rows, 5 blocks, then
// TensorAccessorArgs for position, selects, kv_block_start, block index 0, block index 1 (the first again when count is
// 1), pool select, selection bound.
// Runtime args: the seven buffer addresses in that order.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t count = get_compile_time_arg_val(0);
constexpr uint32_t kv_block_start_mask = get_compile_time_arg_val(1);
constexpr uint32_t select_tiles = get_compile_time_arg_val(2);
constexpr uint32_t cb_stage = get_compile_time_arg_val(3);
constexpr uint32_t rows = get_compile_time_arg_val(4);
constexpr uint32_t blocks = get_compile_time_arg_val(5);

constexpr uint32_t dram_read_grain = 64;
constexpr uint32_t bf16_tile_bytes = 2048;
constexpr uint32_t ring_mask = 3;
// staging layout (bytes from the reserved page): the select's tiles, then P's 64-byte read grain and the scalars
constexpr uint32_t stage_tiles = 0;
constexpr uint32_t stage_scalars = select_tiles * bf16_tile_bytes;

void kernel_main() {
    static_assert(count == 1 || count == 2, "a verify pass completes one or two compressed blocks");
    constexpr auto position_args = TensorAccessorArgs<6>();
    constexpr auto selects_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    constexpr auto kv_block_start_args = TensorAccessorArgs<selects_args.next_compile_time_args_offset()>();
    constexpr auto block_index0_args = TensorAccessorArgs<kv_block_start_args.next_compile_time_args_offset()>();
    constexpr auto block_index1_args = TensorAccessorArgs<block_index0_args.next_compile_time_args_offset()>();
    constexpr auto pool_select_args = TensorAccessorArgs<block_index1_args.next_compile_time_args_offset()>();
    constexpr auto bound_args = TensorAccessorArgs<pool_select_args.next_compile_time_args_offset()>();
    const auto position_in = TensorAccessor(position_args, get_arg_val<uint32_t>(0));
    const auto selects = TensorAccessor(selects_args, get_arg_val<uint32_t>(1));
    const auto kv_block_start_out = TensorAccessor(kv_block_start_args, get_arg_val<uint32_t>(2));
    const auto block_index0_out = TensorAccessor(block_index0_args, get_arg_val<uint32_t>(3));
    const auto block_index1_out = TensorAccessor(block_index1_args, get_arg_val<uint32_t>(4));
    const auto pool_select_out = TensorAccessor(pool_select_args, get_arg_val<uint32_t>(5));
    const auto bound_out = TensorAccessor(bound_args, get_arg_val<uint32_t>(6));

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    stage.reserve_back(1);
    CoreLocalMem<volatile uint32_t> words(stage.get_write_ptr());

    noc.async_read(
        position_in, stage, dram_read_grain, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = stage_scalars});
    noc.async_read_barrier();
    const uint32_t position = words[stage_scalars / 4];
    const uint32_t select = position & ring_mask;
    for (uint32_t t = 0; t < select_tiles; ++t) {
        noc.async_read(
            selects,
            stage,
            bf16_tile_bytes,
            {.page_id = select * select_tiles + t, .offset_bytes = 0},
            {.offset_bytes = stage_tiles + t * bf16_tile_bytes});
    }

    words[stage_scalars / 4 + 4] = position & kv_block_start_mask;
    words[stage_scalars / 4 + 8] = position >> 2;
    words[stage_scalars / 4 + 12] = (position >> 2) + 1;
    const uint32_t complete_blocks = (position + rows) >> 2;
    const uint32_t bound = complete_blocks == 0 ? 1 : complete_blocks;
    words[stage_scalars / 4 + 16] = bound < blocks ? bound : blocks;
    noc.async_write(
        stage, kv_block_start_out, 4, {.offset_bytes = stage_scalars + 16}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(
        stage, block_index0_out, 4, {.offset_bytes = stage_scalars + 32}, {.page_id = 0, .offset_bytes = 0});
    if constexpr (count == 2) {
        noc.async_write(
            stage, block_index1_out, 4, {.offset_bytes = stage_scalars + 48}, {.page_id = 0, .offset_bytes = 0});
    }
    noc.async_write(stage, bound_out, 4, {.offset_bytes = stage_scalars + 64}, {.page_id = 0, .offset_bytes = 0});
    noc.async_read_barrier();
    for (uint32_t t = 0; t < select_tiles; ++t) {
        noc.async_write(
            stage,
            pool_select_out,
            bf16_tile_bytes,
            {.offset_bytes = stage_tiles + t * bf16_tile_bytes},
            {.page_id = t, .offset_bytes = 0});
    }
    noc.async_write_barrier();
}
