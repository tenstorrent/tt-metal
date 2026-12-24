// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// reduce_rendezvous bench reader (NCRISC): load this core's N_SETS partial sets once into cb_src
// (static L1 source, same address on every core) and prepare the TileSum auxiliary tile.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

using namespace dataflow_kernel_lib;

constexpr uint32_t PARTIAL_TILES = get_named_compile_time_arg_val("partial_tiles");
constexpr uint32_t N_SETS = get_named_compile_time_arg_val("n_sets");
constexpr uint32_t LAYOUT = get_named_compile_time_arg_val("layout");
constexpr uint32_t cb_src_id = get_named_compile_time_arg_val("cb_src");
constexpr uint32_t cb_red_zero_id = get_named_compile_time_arg_val("cb_red_zero");
constexpr auto src_args = TensorAccessorArgs<0>();

void kernel_main() {
    const uint32_t core_idx = get_arg_val<uint32_t>(0);
    constexpr uint32_t TILES = PARTIAL_TILES * N_SETS;
    const uint32_t tile_bytes = get_tile_size(cb_src_id);
    const auto acc = TensorAccessor(src_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    cb_reserve_back(cb_src_id, TILES);
    const uint32_t l1 = get_write_ptr(cb_src_id);
    for (uint32_t i = 0; i < TILES; ++i) {
        noc_async_read(acc.get_noc_addr(core_idx * TILES + i), l1 + i * tile_bytes, tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_src_id, TILES);
    if constexpr (LAYOUT == 0) {
        prepare_reduce_auxiliary_tiles<
            cb_red_zero_id,
            compute_kernel_lib::ReduceAlgorithm::TileSum,
            PoolType::SUM,
            ReduceDim::REDUCE_ROW>();
    } else {
        prepare_reduce_auxiliary_tiles<
            cb_red_zero_id,
            compute_kernel_lib::ReduceAlgorithm::TileSum,
            PoolType::SUM,
            ReduceDim::REDUCE_COL>();
    }
}
