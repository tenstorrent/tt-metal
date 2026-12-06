// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill gate (up product + sigmoid + gate * nws + branch sum), reader: one core = a run of `cols` hidden tiles
// [ht0, ht0 + cols) x a run of row tiles.  Once: the core's up-weight tiles (4 branches x 8 rank tiles per column;
// slot (j * 4 + b) * 8 + kt = page kt * 256 + b * 64 + ht0 + j of the flat [288, 8192] weights).  Per row tile: its 8
// rank tiles of lr (page rt * 9 + kt of [M, 288]) and the 4 x cols nws tiles (slot j * 4 + b = page rt * 256 + b * 64
// + ht0 + j), one barrier, pushed.  DRAM reads only, no cross-core traffic.
// Named compile-time args: cb_lr, cb_nws, cb_wu, cols.  Compile-time args: TensorAccessorArgs for lr, nws, weights.
// Runtime args: 0 lr addr, 1 nws addr, 2 weights addr, 3 ht0, 4 first row tile, 5 row-tile count.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t lr_addr = get_arg_val<uint32_t>(0);
    const uint32_t nws_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t ht0 = get_arg_val<uint32_t>(3);
    const uint32_t rt0 = get_arg_val<uint32_t>(4);
    const uint32_t rt_count = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_lr = get_named_compile_time_arg_val("cb_lr");
    constexpr uint32_t cb_nws = get_named_compile_time_arg_val("cb_nws");
    constexpr uint32_t cb_wu = get_named_compile_time_arg_val("cb_wu");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t k_tiles = 8;
    constexpr uint32_t branches = 4;
    constexpr uint32_t lr_row_tiles = 9;
    constexpr uint32_t flat_tiles = 256;  // tiles per row tile of the flat [*, 8192] tensors
    constexpr uint32_t hidden_tiles = 64;
    constexpr auto lr_args = TensorAccessorArgs<0>();
    constexpr auto nws_args = TensorAccessorArgs<lr_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<nws_args.next_compile_time_args_offset()>();

    const auto lr = TensorAccessor(lr_args, lr_addr);
    const auto nws = TensorAccessor(nws_args, nws_addr);
    const auto weights = TensorAccessor(w_args, w_addr);
    const Noc noc;
    DataflowBuffer lr_tiles(cb_lr);
    DataflowBuffer nws_tiles(cb_nws);
    DataflowBuffer wu(cb_wu);
    const uint32_t lr_bytes = get_tile_size(cb_lr);
    const uint32_t nws_bytes = get_tile_size(cb_nws);
    const uint32_t w_bytes = get_tile_size(cb_wu);

    wu.reserve_back(cols * branches * k_tiles);
    for (uint32_t j = 0; j < cols; ++j) {
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                noc.async_read(
                    weights,
                    wu,
                    w_bytes,
                    {.page_id = kt * flat_tiles + b * hidden_tiles + ht0 + j},
                    {.offset_bytes = ((j * branches + b) * k_tiles + kt) * w_bytes});
            }
        }
    }
    noc.async_read_barrier();
    wu.push_back(cols * branches * k_tiles);

    for (uint32_t k = 0; k < rt_count; ++k) {
        const uint32_t rt = rt0 + k;
        lr_tiles.reserve_back(k_tiles);
        nws_tiles.reserve_back(cols * branches);
        for (uint32_t kt = 0; kt < k_tiles; ++kt) {
            noc.async_read(
                lr, lr_tiles, lr_bytes, {.page_id = rt * lr_row_tiles + kt}, {.offset_bytes = kt * lr_bytes});
        }
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t b = 0; b < branches; ++b) {
                noc.async_read(
                    nws,
                    nws_tiles,
                    nws_bytes,
                    {.page_id = rt * flat_tiles + b * hidden_tiles + ht0 + j},
                    {.offset_bytes = (j * branches + b) * nws_bytes});
            }
        }
        noc.async_read_barrier();
        lr_tiles.push_back(k_tiles);
        nws_tiles.push_back(cols * branches);
    }
}
