// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill write (R'[b] = R[b] + bf16(block * inj[b])), reader: a core takes a run of units, unit = (row tile rt,
// column chunk of `cols` hidden tiles), all four branches.  Per unit: the injection tile of rt ([M, 4] tile layout,
// page rt), the chunk's block tiles (page rt * 64 + first + j) and the 4 x cols residual tiles (page (b * mt + rt) * 64
// + first + j), one barrier; then the 4 coefficient tiles (tile b: column 0 = injection column b of the 32 rows, the
// column the compute kernel broadcasts; the other columns are never read).  DRAM reads only.
// Named compile-time args: cb_block, cb_res, cb_coef, cb_inj, cols, chunks (per row tile).  Compile-time args:
// TensorAccessorArgs for block, residual, injection.  Runtime args: 0 block addr, 1 residual addr, 2 injection addr,
// 3 first unit, 4 unit count, 5 row tiles of R (mt).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t block_addr = get_arg_val<uint32_t>(0);
    const uint32_t residual_addr = get_arg_val<uint32_t>(1);
    const uint32_t injection_addr = get_arg_val<uint32_t>(2);
    const uint32_t unit0 = get_arg_val<uint32_t>(3);
    const uint32_t unit_count = get_arg_val<uint32_t>(4);
    const uint32_t mt = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_inj = get_named_compile_time_arg_val("cb_inj");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t chunks = get_named_compile_time_arg_val("chunks");
    constexpr uint32_t hidden_tiles = 64;
    constexpr uint32_t branches = 4;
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
    DataflowBuffer coef_tiles(cb_coef);
    DataflowBuffer inj_tile(cb_inj);

    inj_tile.reserve_back(1);  // staging only: never pushed
    const uint32_t inj_base = inj_tile.get_write_ptr();
    for (uint32_t u = 0; u < unit_count; ++u) {
        const uint32_t rt = (unit0 + u) / chunks;
        const uint32_t first = ((unit0 + u) % chunks) * cols;
        block_tiles.reserve_back(cols);
        residual_tiles.reserve_back(branches * cols);
        coef_tiles.reserve_back(branches);
        noc.async_read(injection, inj_tile, tile_bytes, {.page_id = rt}, {.offset_bytes = 0});
        for (uint32_t j = 0; j < cols; ++j) {
            noc.async_read(
                block,
                block_tiles,
                tile_bytes,
                {.page_id = rt * hidden_tiles + first + j},
                {.offset_bytes = j * tile_bytes});
        }
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t j = 0; j < cols; ++j) {
                noc.async_read(
                    residual,
                    residual_tiles,
                    tile_bytes,
                    {.page_id = (b * mt + rt) * hidden_tiles + first + j},
                    {.offset_bytes = (b * cols + j) * tile_bytes});
            }
        }
        noc.async_read_barrier();
        // bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15)
        const CoreLocalMem<volatile uint16_t> src(inj_base);
        const CoreLocalMem<volatile uint16_t> dst(coef_tiles.get_write_ptr());
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t row_start = (r >> 4) * 512 + (r & 15) * 16;
                dst[b * (tile_bytes / 2) + row_start] = src[row_start + b];
            }
        }
        block_tiles.push_back(cols);
        residual_tiles.push_back(branches * cols);
        coef_tiles.push_back(branches);
    }
}
