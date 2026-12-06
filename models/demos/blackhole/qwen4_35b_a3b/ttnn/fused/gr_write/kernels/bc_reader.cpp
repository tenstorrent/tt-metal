// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_write, "bc" form: one core = one branch x `cols` consecutive hidden columns.  Reads the block tiles and the
// branch's residual tiles of its columns plus the coefficients of its branch, with one barrier, then builds the
// coefficient tile (column 0 = coef[row], the column the compute broadcasts; the other columns are never read).
//   coef_vec = 1: the injection operand is the 4 x 32 bf16 vector page (256 B, element branch * 32 + row): 32 stores.
//   coef_vec = 0: the stock injection tile [32, 32] (columns 0..3 valid): column `branch` is moved into column 0.
// Named compile-time args: cb_block, cb_res, cb_coef, hidden_tiles, cols, coef_vec.  Compile-time args:
// TensorAccessorArgs for block, residual, injection, chained from 0.
// Runtime args: 0 block addr, 1 residual addr, 2 injection addr, 3 branch, 4 first column.
// Define GW_PACK_USERS = B: the block operand is the packed all-reduce payload (ar_pack), gathered per tile.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#ifdef GW_PACK_USERS
#include "../../ar_pack/kernels/ar_pack.h"
#endif

void kernel_main() {
    const uint32_t block_addr = get_arg_val<uint32_t>(0);
    const uint32_t residual_addr = get_arg_val<uint32_t>(1);
    const uint32_t injection_addr = get_arg_val<uint32_t>(2);
    const uint32_t branch = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_vec = get_named_compile_time_arg_val("cb_vec");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t coef_vec = get_named_compile_time_arg_val("coef_vec");
    constexpr auto block_args = TensorAccessorArgs<0>();
    constexpr auto residual_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();
    constexpr auto injection_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();

    const auto block = TensorAccessor(block_args, block_addr);
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto injection = TensorAccessor(injection_args, injection_addr);
    const uint32_t tile_bytes = get_tile_size(cb_block);
    const Noc noc;
    DataflowBuffer block_tiles(cb_block);
    DataflowBuffer residual_tiles(cb_res);
    DataflowBuffer coef_tile(cb_coef);
    DataflowBuffer vec_page(cb_vec);

    block_tiles.reserve_back(cols);
    residual_tiles.reserve_back(cols);
    coef_tile.reserve_back(1);
    if constexpr (coef_vec) {
        vec_page.reserve_back(1);
        noc.async_read(injection, vec_page, 256, {.page_id = 0}, {.offset_bytes = 0});
    } else {
        noc.async_read(injection, coef_tile, tile_bytes, {.page_id = 0}, {.offset_bytes = 0});
    }
    for (uint32_t j = 0; j < cols; ++j) {
#ifdef GW_PACK_USERS
        // packed all-reduce payload: the tile's B live rows are 2 runs of B * 32 B, the dead rows are zeroed
        ar_pack::gather_tile<GW_PACK_USERS>(noc, block, block_tiles, j * tile_bytes, first + j);
#else
        noc.async_read(block, block_tiles, tile_bytes, {.page_id = first + j}, {.offset_bytes = j * tile_bytes});
#endif
        noc.async_read(
            residual,
            residual_tiles,
            tile_bytes,
            {.page_id = hidden_tiles * branch + first + j},
            {.offset_bytes = j * tile_bytes});
    }
    noc.async_read_barrier();
    // bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15)
    const CoreLocalMem<volatile uint16_t> tile_words(coef_tile.get_write_ptr());
    if constexpr (coef_vec) {
        const CoreLocalMem<volatile uint16_t> vec_words(vec_page.get_write_ptr());
        for (uint32_t r = 0; r < 32; ++r) {
            tile_words[(r >> 4) * 512 + (r & 15) * 16] = vec_words[branch * 32 + r];
        }
    } else {
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row_start = (r >> 4) * 512 + (r & 15) * 16;
            tile_words[row_start] = tile_words[row_start + branch];
        }
    }
    block_tiles.push_back(cols);
    residual_tiles.push_back(cols);
    coef_tile.push_back(1);
}
