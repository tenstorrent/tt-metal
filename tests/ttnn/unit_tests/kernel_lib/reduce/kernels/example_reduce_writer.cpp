// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Example: optionally produce the reduce() auxiliary tiles, then write the reduced tiles to an interleaved tensor.
// The writer is idle until the first output, so producing the auxiliary tiles here keeps them off the reader's
// input-streaming path.
//   compile-time args: [produce_auxiliary, algorithm, pool_type, reduce_dim, partial_elements, TensorAccessorArgs...]
//   runtime args:      [dst_addr, num_output_tiles, scale_bits]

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
constexpr auto dst_args = TensorAccessorArgs<5>();

constexpr uint32_t cb_auxiliary = 1;
constexpr uint32_t cb_output = 16;

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_output_tiles = get_arg_val<uint32_t>(1);
    const float scale = __builtin_bit_cast(float, get_arg_val<uint32_t>(2));

    std::optional<DataflowBufferAnyPattern> auxiliary;
    if constexpr (produce_auxiliary) {
        auxiliary.emplace(cb_auxiliary);
        dataflow_kernel_lib::
            prepare_reduce_auxiliary_tiles<cb_auxiliary, algorithm, pool_type, reduce_dim, partial_elements>(
                *auxiliary, scale);
    }

    const uint32_t page_bytes = get_local_cb_interface(cb_output).fifo_page_size;
    const auto dst = TensorAccessor(dst_args, dst_addr);
    Noc noc;
    DataflowBuffer output(cb_output);
    for (uint32_t tile = 0; tile < num_output_tiles; ++tile) {
        output.wait_front(1);
        noc.async_write(output, dst, page_bytes, {}, {.page_id = tile});
        noc.async_writes_flushed();
        output.pop_front(1);
    }
    noc.async_write_barrier();
}
