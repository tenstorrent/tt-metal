// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "gather_common.hpp"

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"

#include <cstdint>

// RM gather reader: column-distributed multi-core. Each core owns [w_start, w_start+w_per_core) of every row.
// Reads its index slice via noc_async_read_sharded (per-shard page size); writes gather result to output_dfb.
void kernel_main() {
    // Runtime args
    const uint32_t w_per_core = get_arg(args::w_per_core);
    const uint32_t w_start = get_arg(args::w_start);
    const uint32_t core_id = get_arg(args::core_id);

    // Compile time args
    constexpr uint32_t H = get_arg(args::H);
    constexpr uint32_t W_input = get_arg(args::W_input);
    constexpr uint32_t W_index = get_arg(args::W_index);
    constexpr uint32_t input_tensor_data_format_size = get_arg(args::input_tensor_data_format_size);
    constexpr uint32_t input_index_tensor_data_format_size = get_arg(args::input_index_tensor_data_format_size);
    constexpr uint32_t output_tensor_data_format_size = get_arg(args::output_tensor_data_format_size);

    // Idle cores (work_per_core == 0 from split_work_to_cores) skip without touching DFBs.
    if (w_per_core == 0) {
        return;
    }

    constexpr uint32_t one_stick = 1;
    const uint32_t input_index_byte_offset = w_start * input_index_tensor_data_format_size;
    const uint32_t input_index_slice_bytes = w_per_core * input_index_tensor_data_format_size;

    const auto input_index_accessor = TensorAccessor(tensor::input_index_tensor);

    Noc noc;
    DataflowBuffer input_dfb(dfb::input_tensor);
    // Holds this core's slice of one index stick. Only this kernel touches the index slice, so the index slice
    // needs no dataflow buffer.
    Scratchpad<volatile type_from_data_format_size_t<input_index_tensor_data_format_size>> input_index_scratch(
        scratch::input_index_tensor);
    DataflowBuffer output_dfb(dfb::output_tensor);

    for (uint32_t h = 0; h < H; h++) {
        tt::data_movement::common::noc_async_read_sharded(
            noc,
            input_index_scratch.local_mem(),
            input_index_accessor,
            /*src_id=*/h,
            /*offset=*/input_index_byte_offset,
            /*size=*/input_index_slice_bytes);
        noc.async_read_barrier();

        input_dfb.wait_front(one_stick);
        output_dfb.reserve_back(one_stick);

        const uint32_t input_l1_read_addr = input_dfb.get_read_ptr();
        const uint32_t output_l1_write_addr = output_dfb.get_write_ptr();

        // On Quasar the NoC wrote the index slice without going through the cache of this core. The lock makes
        // the reads of the index slice see the data that the NoC wrote. The lock does nothing on Wormhole and
        // Blackhole.
        const auto input_index_lock = input_index_scratch.scoped_lock(0, w_per_core);

        // Linear gather over this core's slice: output[w] = input[index[w]] for
        // w in [0, w_per_core). The full input row is in input_dfb so any index is valid.
        for (uint32_t w_local = 0; w_local < w_per_core; w_local++) {
            const uint32_t global_index = input_index_scratch[w_local];
            const uint32_t value =
                get_value_from_stick(input_l1_read_addr, global_index, input_tensor_data_format_size);
            write_value_to_stick(output_l1_write_addr, w_local, output_tensor_data_format_size, value);
        }

        output_dfb.push_back(one_stick);
        input_dfb.pop_front(one_stick);
    }
}
