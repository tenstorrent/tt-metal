// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of reader_unary_transpose_wh_universal_input_cols_partitioned.cpp (interleaved H/W
// reduce reader). Streams input tiles into the input DFB in the chunked N/W_skip/H/W_chunk order. CB indices →
// dfb:: bindings, source TensorAccessor → tensor:: binding (src_addr runtime arg gone), CTAs/RTAs named.
// With T threads, thread t reads columns t, t + T, ... of the node for compute thread t.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t col_start_tile_id = get_arg(args::col_start_tile_id);
    const uint32_t curr_col_in_batch = get_arg(args::curr_col_in_batch);
    const uint32_t num_cols = get_arg(args::num_cols);

    constexpr uint32_t Ht = get_arg(args::Ht);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr bool use_welford = get_arg(args::use_welford) != 0;

    constexpr DataFormat reduce_format = get_dataformat(dfb::in);
    constexpr bool use_sfpu_reduce_path = is_sfpu_reduce_path<REDUCE_OP, REDUCE_DIM, reduce_format>();
    constexpr uint32_t row_chunk = use_welford ? 1
                                               : (use_sfpu_reduce_path ? (compute_kernel_lib::DEST_AUTO_LIMIT - 1)
                                                                       : compute_kernel_lib::DEST_AUTO_LIMIT);

    constexpr uint32_t onetile = 1;

    const auto tensor_accessor = TensorAccessor(tensor::input);

    Noc noc;
    DataflowBuffer cb_in0(dfb::in);
    const uint32_t tile_bytes = cb_in0.get_entry_size();

    // Columns are numbered across batches: column c is tile column c % Wt of batch c / Wt (Ht * Wt tiles per batch).
    const uint32_t first_col = (col_start_tile_id - curr_col_in_batch) / (Ht * Wt) * Wt + curr_col_in_batch;
    // This thread's columns (every T-th of the node's), in groups of row_chunk columns, each group row by row.
    const uint32_t T = get_num_threads();
    for (uint32_t i = get_my_thread_id(); i < num_cols; i += row_chunk * T) {
        const uint32_t group_end = std::min(i + row_chunk * T, num_cols);
        for (uint32_t j = 0; j < Ht; ++j) {
            for (uint32_t k = i; k < group_end; k += T) {
                const uint32_t col = first_col + k;
                cb_in0.reserve_back(onetile);
                noc.async_read(
                    tensor_accessor,
                    cb_in0,
                    tile_bytes,
                    {.page_id = col / Wt * Ht * Wt + j * Wt + col % Wt},
                    {.offset_bytes = 0});
                noc.async_read_barrier();
                cb_in0.push_back(onetile);
            }
        }
    }
}
