// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Example: read a [batches, Ht, Wt] interleaved tile tensor in the blocks the compute kernel's
// BulkWaitBulkPop reduce() waits for, and optionally produce its auxiliary tiles.
//   compile-time args: [produce_auxiliary, algorithm, pool_type, reduce_dim, partial_elements,
//                       Ht, Wt, batches, col_group, TensorAccessorArgs...]
//   runtime args:      [src_addr, scale_bits]

#include <cstdint>
#include <optional>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

constexpr bool produce_auxiliary = get_compile_time_arg_val(0);
constexpr auto algorithm = static_cast<compute_kernel_lib::ReduceAlgorithm>(get_compile_time_arg_val(1));
constexpr auto pool_type = static_cast<ckernel::PoolType>(get_compile_time_arg_val(2));
constexpr auto reduce_dim = static_cast<ckernel::ReduceDim>(get_compile_time_arg_val(3));
constexpr uint32_t partial_elements = get_compile_time_arg_val(4);
constexpr uint32_t Ht = get_compile_time_arg_val(5);
constexpr uint32_t Wt = get_compile_time_arg_val(6);
constexpr uint32_t batches = get_compile_time_arg_val(7);
constexpr uint32_t col_group = get_compile_time_arg_val(8);
constexpr auto src_args = TensorAccessorArgs<9>();

constexpr uint32_t cb_input = 0;
constexpr uint32_t cb_auxiliary = 1;

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const float scale = __builtin_bit_cast(float, get_arg_val<uint32_t>(1));

    std::optional<DataflowBufferAnyPattern> auxiliary;
    if constexpr (produce_auxiliary) {
        auxiliary.emplace(cb_auxiliary);
        dataflow_kernel_lib::
            prepare_reduce_auxiliary_tiles<cb_auxiliary, algorithm, pool_type, reduce_dim, partial_elements>(
                *auxiliary, scale);
    }

    const uint32_t page_bytes = get_local_cb_interface(cb_input).fifo_page_size;
    const auto src = TensorAccessor(src_args, src_addr);
    Noc noc;
    DataflowBuffer input(cb_input);

    auto read_block = [&](uint32_t nc, uint32_t ht_begin, uint32_t ht_end, uint32_t wt_begin, uint32_t wt_end) {
        const uint32_t num_tiles = (ht_end - ht_begin) * (wt_end - wt_begin);
        input.reserve_back(num_tiles);
        uint32_t offset = 0;
        for (uint32_t ht = ht_begin; ht < ht_end; ++ht) {
            for (uint32_t wt = wt_begin; wt < wt_end; ++wt) {
                noc.async_read(src, input, page_bytes, {.page_id = (nc * Ht + ht) * Wt + wt}, {.offset_bytes = offset});
                offset += page_bytes;
            }
        }
        noc.async_read_barrier();
        input.push_back(num_tiles);
    };

    for (uint32_t nc = 0; nc < batches; ++nc) {
        if constexpr (reduce_dim == ckernel::ReduceDim::REDUCE_ROW) {
            for (uint32_t ht = 0; ht < Ht; ++ht) {
                read_block(nc, ht, ht + 1, 0, Wt);
            }
        } else if constexpr (reduce_dim == ckernel::ReduceDim::REDUCE_COL) {
            // A REDUCE_COL block is Ht rows of col_group columns: the output_group the compute call passes.
            for (uint32_t wt = 0; wt < Wt; wt += col_group) {
                read_block(nc, 0, Ht, wt, wt + col_group < Wt ? wt + col_group : Wt);
            }
        } else {
            read_block(nc, 0, Ht, 0, Wt);
        }
    }
}
