// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Wormhole single-row sharded RMSNorm reader: this core's slice of the row -> row 0 of zeroed 32x32 tiles (cb_xt),
// and its gamma tiles (row 0 gamma, the rest the tensor's zero padding) straight from DRAM (cb_gamma).

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "sharded_rmsnorm_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_x_id = get_compile_time_arg_val(0);   // the row: the input shard (RM) or a scratch copy
    constexpr uint32_t cb_in_id = get_compile_time_arg_val(1);  // the input shard's tiles (TILE input)
    constexpr uint32_t cb_xt_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gamma_id = get_compile_time_arg_val(3);
    constexpr uint32_t w_tiles = get_compile_time_arg_val(4);
    constexpr bool input_is_rm = get_compile_time_arg_val(5) != 0;
    constexpr bool has_residual = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t cb_res_id = get_compile_time_arg_val(7);  // the residual shard (a row)
    constexpr uint32_t cb_rt_id = get_compile_time_arg_val(8);   // ... in 32x32 tiles
    constexpr auto weight_args = TensorAccessorArgs<9>();

    const uint32_t weight_addr = get_arg_val<uint32_t>(0);
    const uint32_t core_idx = get_arg_val<uint32_t>(1);

    constexpr uint32_t kFaceRowBytes = 16 * sizeof(uint16_t);
    constexpr uint32_t kFaceBytes = 16 * kFaceRowBytes;
    constexpr uint32_t kRowTileBytes = 2 * kFaceRowBytes;
    constexpr uint32_t kTileBytes = 32 * 32 * sizeof(uint16_t);

    // 1. The row (RM input: the shard itself; TILE input: row 0 of each input tile, copied out).
    CircularBuffer cb_x(cb_x_id);
    cb_x.reserve_back(w_tiles);
    if constexpr (!input_is_rm) {
        invalidate_l1_cache();
        const uint32_t in_addr = get_write_ptr(cb_in_id);
        const uint32_t x_addr = cb_x.get_write_ptr();
        for (uint32_t t = 0; t < w_tiles; ++t) {
            const uint32_t tile_base = in_addr + t * kTileBytes;
            sharded_rmsnorm_detail::copy_l1_words(x_addr + t * kRowTileBytes, tile_base, kFaceRowBytes);
            sharded_rmsnorm_detail::copy_l1_words(
                x_addr + t * kRowTileBytes + kFaceRowBytes, tile_base + kFaceBytes, kFaceRowBytes);
        }
    }
    cb_x.push_back(w_tiles);

    // 2. Into row 0 of zeroed 32x32 tiles for compute.
    CircularBuffer cb_xt(cb_xt_id);
    cb_xt.reserve_back(w_tiles);
    sharded_rmsnorm_detail::scatter_row_to_tiles(cb_x_id, w_tiles, cb_xt_id, cb_xt.get_write_ptr(), 0, w_tiles);
    cb_xt.push_back(w_tiles);
    cb_x.pop_front(w_tiles);
    if constexpr (has_residual) {
        CircularBuffer cb_res(cb_res_id);
        CircularBuffer cb_rt(cb_rt_id);
        cb_res.reserve_back(w_tiles);
        cb_res.push_back(w_tiles);
        cb_rt.reserve_back(w_tiles);
        sharded_rmsnorm_detail::scatter_row_to_tiles(cb_res_id, w_tiles, cb_rt_id, cb_rt.get_write_ptr(), 0, w_tiles);
        cb_rt.push_back(w_tiles);
        cb_res.pop_front(w_tiles);
    }

    // 3. This core's gamma tiles.
    CircularBuffer cb_gamma(cb_gamma_id);
    cb_gamma.reserve_back(w_tiles);
    const uint32_t gamma_addr = cb_gamma.get_write_ptr();
    const auto weight_acc = TensorAccessor(weight_args, weight_addr);
    for (uint32_t t = 0; t < w_tiles; ++t) {
        noc_async_read(weight_acc.get_noc_addr(core_idx * w_tiles + t), gamma_addr + t * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();
    cb_gamma.push_back(w_tiles);
}
