// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Out-projection worker BRISC inside the rows scan program: waits until every scan item has written its gated
// columns (the scan writers raise this core's count, fused_started), reads the gated tile's k_tiles tiles into in0
// (kb per push) for gdn_in's matmul compute, then writes this core's output tiles (nc per chunk) of the partial.
// With rows > 0 the in0 tiles are zeroed while the scan runs and only tile rows 0..rows-1 are read (the gated tile's
// other rows are exact zeros).
// With packed_out (rows > 0) each output tile's rows are also written as row_ccl's packed row (row_ccl.h: the two face
// runs at packed_tile t and packed_tile t + piece of slice t / 20's page) for the row reduce-scatter.
// Compile-time args: 0 in0 cb, 1 out cb, 2 k_tiles, 3 kb, 4 chunks, 5 nc, 6 output tiles, 7 rows (0: whole tiles),
// 8 packed_out; then TensorAccessorArgs of gated, partial and packed.  Runtime args: 0 gated, 1 partial addresses,
// 2 first output tile, 3 count, 4 call-count global semaphores, 5 raisers, 6 packed address (the partial's without
// packed_out).

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "../../kernels/row_mask.h"

constexpr uint32_t c_in0 = get_compile_time_arg_val(0);
constexpr uint32_t c_out = get_compile_time_arg_val(1);
constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
constexpr uint32_t kb = get_compile_time_arg_val(3);
constexpr uint32_t chunks = get_compile_time_arg_val(4);
constexpr uint32_t nc = get_compile_time_arg_val(5);
constexpr uint32_t out_tiles = get_compile_time_arg_val(6);
constexpr uint32_t rows = get_compile_time_arg_val(7);
constexpr bool packed_out = get_compile_time_arg_val(8) != 0;
constexpr auto gated_args = TensorAccessorArgs<9>();
constexpr auto partial_args = TensorAccessorArgs<gated_args.next_compile_time_args_offset()>();
constexpr auto packed_args = TensorAccessorArgs<partial_args.next_compile_time_args_offset()>();
constexpr uint32_t tile_bytes = 2048;
static_assert(k_tiles % kb == 0, "whole K blocks");
static_assert(rows <= fused_rows::face_rows, "the rows form reads rows of the top faces");
static_assert(!packed_out || rows > 0, "the packed rows need the rows form");
constexpr uint32_t slice_tiles = 20, row_run = rows * fused_rows::half_row_bytes, piece = (row_run + 63) / 64 * 64;

void kernel_main() {
    const auto gated = TensorAccessor(gated_args, get_arg_val<uint32_t>(0));
    const auto partial = TensorAccessor(partial_args, get_arg_val<uint32_t>(1));
    const uint32_t first = get_arg_val<uint32_t>(2);
    const auto packed = TensorAccessor(packed_args, get_arg_val<uint32_t>(6));
    const fused_started::Started count{get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4)};
    if constexpr (rows == 0) {
        count.begin_and_wait(get_arg_val<uint32_t>(5));
        for (uint32_t k = 0; k < k_tiles; k += kb) {
            cb_reserve_back(c_in0, kb);
            const uint32_t l1 = get_write_ptr(c_in0);
            for (uint32_t kk = 0; kk < kb; ++kk) {
                noc_async_read(gated.get_noc_addr(k + kk), l1 + kk * tile_bytes, tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(c_in0, kb);
        }
    } else {
        cb_reserve_back(c_in0, k_tiles);
        const uint32_t l1 = get_write_ptr(c_in0);
        const uint64_t zeros = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
        for (uint32_t offset = 0; offset < k_tiles * tile_bytes; offset += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, l1 + offset, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        count.begin_and_wait(get_arg_val<uint32_t>(5));
        for (uint32_t k = 0; k < k_tiles; ++k) {
            noc_async_read(gated.get_noc_addr(k), l1 + k * tile_bytes, row_run);
            noc_async_read(
                gated.get_noc_addr(k, fused_rows::face_bytes), l1 + k * tile_bytes + fused_rows::face_bytes, row_run);
        }
        noc_async_read_barrier();
        cb_push_back(c_in0, k_tiles);
    }
    for (uint32_t c = 0; c < chunks; ++c) {
        cb_wait_front(c_out, nc);
        const uint32_t rd = get_read_ptr(c_out);
        for (uint32_t j = 0; j < nc; ++j) {
            const uint32_t tile = first + c * nc + j;
            if (tile < out_tiles) {
                noc_async_write(rd + j * tile_bytes, partial.get_noc_addr(tile), tile_bytes);
                if constexpr (packed_out) {
                    const uint64_t at = packed.get_noc_addr(tile / slice_tiles, (tile % slice_tiles) * 2 * piece);
                    noc_async_write(rd + j * tile_bytes, at, row_run);
                    noc_async_write(rd + j * tile_bytes + fused_rows::face_bytes, at + piece, row_run);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(c_out, nc);
    }
}
