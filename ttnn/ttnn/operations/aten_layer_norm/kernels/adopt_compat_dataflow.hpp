// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// adopt-eval shim (op-local, no change to the base): the DataflowBuffer form of the reduce-scaler helper that a
// tt-op-lib op (pin b5df3ad3989) calls, forwarded to the base 933469be's id-only helper.
#pragma once

#include <type_traits>

#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

namespace dataflow_kernel_lib {

template <
    uint32_t dfb_id,
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t reduce_factor = SUM_AND_MAX_REDUCE_FACTOR,
    typename DFB,
    std::enable_if_t<!std::is_integral_v<std::decay_t<DFB>>, int> = 0>
FORCE_INLINE void calculate_and_prepare_reduce_scaler(
    DFB&, uint32_t valid_reduce_dim_elements_in_tile = tt::constants::TILE_WIDTH) {
    calculate_and_prepare_reduce_scaler<dfb_id, pool_type, reduce_dim, reduce_factor>(
        valid_reduce_dim_elements_in_tile);
}

}  // namespace dataflow_kernel_lib
