// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Drain-only writer for the fused Wan2.2 distributed RMSNorm op, for the local path (ring_size == 1 or
 * per_head_norm): the compute kernel pushes stats directly into stats_gathered, so this kernel only
 * populates compute's scalar CBs and drains output to DRAM. The all-gather path uses
 * dit_rmsnorm_fused_worker_writer.cpp.
 */

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
// Writer always populates compute's reduce-scalar / epsilon / trans_mat CBs
// (shared helper, used by both writers) so the reader starts input reads ASAP.
#include "dit_rmsnorm_scalar_setup.hpp"

void kernel_main() {
    // ---------- compile-time args ----------
    constexpr uint32_t output_cb = dfb::output;
    constexpr uint32_t num_tile_cols = get_arg(args::num_tile_cols);
    constexpr uint32_t block_size = get_arg(args::block_size);
    // Output tensor has shape [1, num_heads_per_device, N, head_dim]; the
    // compute kernel processes the input as if it were [1, 1, N, H_full] where
    // H_full = num_heads_per_device * head_dim. The two tile-page layouts
    // only agree when total_num_tile_rows == 1. Otherwise the writer must
    // map (tile_row, col_tile) → (head, t_row, t_col_in_head) to address the
    // right page in the 4D output.
    constexpr uint32_t head_dim_tiles = get_arg(args::head_dim_tiles);
    constexpr uint32_t num_workers = get_arg(args::num_workers);

    // The writer always populates compute's reduce_scalar_* / epsilon /
    // transformation_mat CBs so the reader can start the input read immediately.
    constexpr uint32_t reduce_scalar_sum_cb = dfb::reduce_scalar_sum;
    constexpr uint32_t reduce_scalar_avg_cb = dfb::reduce_scalar_avg;
    constexpr uint32_t epsilon_cb = dfb::epsilon;
    constexpr uint32_t transformation_mat_cb = dfb::transformation_mat;
    constexpr uint32_t reduce_factor = get_arg(args::reduce_factor);
    constexpr uint32_t epsilon_bits = get_arg(args::eps_bits);
    constexpr uint32_t fuse_rope = get_arg(args::fuse_rope);

    // ---------- runtime args ----------
    // Live folded tile-row count: the head-split output stride and this worker's row range.
    const uint32_t total_num_tile_rows = get_arg(args::num_tile_rows);
    const uint32_t worker_index = get_arg(args::worker_index);
    const uint32_t rows_per_worker = ttnn::runtime_length::div_up(total_num_tile_rows, num_workers);
    const uint32_t tile_row_start =
        ttnn::runtime_length::core_start(worker_index, rows_per_worker, total_num_tile_rows);
    const uint32_t tile_row_end = ttnn::runtime_length::core_end(worker_index, rows_per_worker, total_num_tile_rows);

    Noc noc;
    DataflowBuffer sum_dfb(reduce_scalar_sum_cb), avg_dfb(reduce_scalar_avg_cb);
    DataflowBuffer eps_dfb(epsilon_cb), transmat_dfb(transformation_mat_cb);
    DataflowBuffer cb_output(output_cb);

    const uint32_t output_tile_bytes = cb_output.get_tile_size();
    const auto output_accessor = TensorAccessor(tensor::output);
    // Page size, distinct from output_tile_bytes above, which is the CB slot stride.
    const uint32_t output_page_bytes = output_accessor.get_aligned_page_size();

    // Populate compute's reduce-scalar / epsilon / trans_mat CBs before the output
    // drain — compute blocks on these at its very top.
    dit_rmsnorm_generate_scalars_and_transmat<
        reduce_scalar_sum_cb,
        reduce_scalar_avg_cb,
        epsilon_cb,
        transformation_mat_cb,
        reduce_factor,
        static_cast<bool>(fuse_rope)>(
        sum_dfb, avg_dfb, eps_dfb, transmat_dfb, epsilon_bits, TensorAccessor(tensor::transformation_mat));

    // =================== Drain output_cb to DRAM ===================
    // Output page index for [1, num_heads, N, head_dim] tile (h, t_row, t_col):
    //   page = h * total_num_tile_rows * head_dim_tiles + t_row * head_dim_tiles + t_col
    // The kernel produces tile (tile_row, col_tile + i) where
    //   h = (col_tile + i) / head_dim_tiles
    //   t_col = (col_tile + i) % head_dim_tiles
    // For num_heads_per_device == 1 (head_dim_tiles == num_tile_cols), this
    // collapses to tile_row * num_tile_cols + col_tile + i.
    for (uint32_t tile_row = tile_row_start; tile_row < tile_row_end; tile_row++) {
        for (uint32_t col_tile = 0; col_tile < num_tile_cols; col_tile += block_size) {
            const uint32_t tiles_in_block =
                ((num_tile_cols - col_tile) >= block_size) ? block_size : (num_tile_cols - col_tile);
            // Compute pushes `block_size` slots per col-block even when only
            // `tiles_in_block` are valid; wait+pop the full block but only
            // NoC-write the valid tiles. Without this, multi-chunk overflows
            // output_cb because over-pushed garbage slots never drain.
            cb_output.wait_front(block_size);
            uint32_t output_rd_ptr = cb_output.get_read_ptr();

            for (uint32_t i = 0; i < tiles_in_block; i++) {
                const uint32_t c = col_tile + i;
                const uint32_t h = c / head_dim_tiles;
                const uint32_t t_col = c - h * head_dim_tiles;
                const uint32_t output_tile_idx =
                    h * total_num_tile_rows * head_dim_tiles + tile_row * head_dim_tiles + t_col;
                noc.async_write(
                    CoreLocalMem<uint32_t>(output_rd_ptr),
                    output_accessor,
                    output_page_bytes,
                    {},
                    {.page_id = output_tile_idx});
                output_rd_ptr += output_tile_bytes;
            }
            // _flushed (write request committed to NoC) instead of _barrier
            // (round-trip ACK). L1 source can be reused once the write has
            // left the core. Final barrier at end of kernel ensures all
            // writes complete before exit.
            noc.async_writes_flushed();
            cb_output.pop_front(block_size);
        }
    }
    // Final barrier — all in-flight output writes must complete before exit.
    noc.async_write_barrier();
}
