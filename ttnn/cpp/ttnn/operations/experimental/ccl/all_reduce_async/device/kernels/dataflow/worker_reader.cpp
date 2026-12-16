// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "api/buffer_types.hpp"
#include <cstdint>
#include <utility>

using address_t = uint32_t;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t my_chip_id = get_compile_time_arg_val(0);
constexpr uint32_t cb0_id = get_compile_time_arg_val(1);
constexpr uint32_t tensor0_page_size = get_compile_time_arg_val(2);
constexpr auto input_args = TensorAccessorArgs<3>();

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////

    size_t arg_idx = 0;
    // The base address of the input tensor
    address_t tensor_address0 = get_common_arg_val<address_t>(ttnn::ccl::AllReduceReaderCommonArgs::input);
    uint32_t num_tiles_per_core = get_arg_val<uint32_t>(arg_idx++);
    uint32_t num_tiles_to_read = get_arg_val<uint32_t>(arg_idx++);
    uint32_t first_core_tile_start_offset = get_arg_val<uint32_t>(arg_idx++);
    // Then one shard id per input core of this link, in the order the loop below visits the cores
    const uint32_t shard_ids_arg_idx = arg_idx;

    Noc noc_obj;
    CircularBuffer cb0(cb0_id);
    const auto input = TensorAccessor(input_args, tensor_address0);
    const ShardView input_shards(input);

    // Read the input tiles shard by shard, starting inside the first shard
    uint32_t tiles_read = 0;
    uint32_t shard_tile_id = first_core_tile_start_offset;
    uint32_t core_id = 0;
    while (tiles_read < num_tiles_to_read) {
        uint32_t num_tiles_to_read_this_core =
            std::min(num_tiles_per_core - shard_tile_id, num_tiles_to_read - tiles_read);
        cb0.reserve_back(num_tiles_to_read_this_core);

        noc_obj.async_read(
            input_shards,
            cb0,
            num_tiles_to_read_this_core * tensor0_page_size,
            {.shard_id = get_arg_val<uint32_t>(shard_ids_arg_idx + core_id),
             .offset_bytes = shard_tile_id * tensor0_page_size},
            {});
        noc_obj.async_read_barrier();

        cb0.push_back(num_tiles_to_read_this_core);
        tiles_read += num_tiles_to_read_this_core;
        shard_tile_id = 0;
        core_id++;
    }
}
