// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// reduce_rendezvous bench compute: per chunk, (stand-in for gather+mm1+mm2) wait WORK + skew cycles on the
// packer, push a data-less cb_partial token (the writer reads the data from the static set n % N_SETS), then
// the owner sum exactly as the op: compute_kernel_lib::reduce<SUM, ..., TileSum, Skip> of G partials -> cb_y.
#include <stdint.h>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

constexpr uint32_t PARTIAL_TILES = get_named_compile_time_arg_val("partial_tiles");
constexpr uint32_t G = get_named_compile_time_arg_val("n_groups");
constexpr uint32_t T_OWN = get_named_compile_time_arg_val("t_own");
constexpr uint32_t N_CHUNKS = get_named_compile_time_arg_val("n_chunks");
constexpr uint32_t WORK = get_named_compile_time_arg_val("work_cycles");
constexpr uint32_t SKEW = get_named_compile_time_arg_val("skew_cycles");
constexpr uint32_t LAYOUT = get_named_compile_time_arg_val("layout");
constexpr uint32_t cb_partial = get_named_compile_time_arg_val("cb_partial");
constexpr uint32_t cb_red_in = get_named_compile_time_arg_val("cb_red_in");
constexpr uint32_t cb_red_zero = get_named_compile_time_arg_val("cb_red_zero");
constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");

void kernel_main() {
    const uint32_t g = get_arg_val<uint32_t>(1);
    const uint32_t s = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(cb_red_in, cb_red_zero, cb_y);
    for (uint32_t n = 0; n < N_CHUNKS; ++n) {
        if constexpr (WORK + SKEW > 0) {
            const uint32_t d = WORK + ((g * 7 + s * 3 + n * 5) % 8) * (SKEW / 8);
            PACK((ckernel::wait(d)));
        }
        cb_reserve_back(cb_partial, PARTIAL_TILES);
        cb_push_back(cb_partial, PARTIAL_TILES);
        if constexpr (LAYOUT == 0) {
            compute_kernel_lib::reduce<
                PoolType::SUM,
                ReduceDim::REDUCE_ROW,
                cb_red_in,
                cb_red_zero,
                cb_y,
                compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
                compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ReduceFp32Mode::Fast,
                compute_kernel_lib::ReduceAlgorithm::TileSum,
                compute_kernel_lib::ReduceWithinTile::Skip>(compute_kernel_lib::ReduceInputBlockShape::of(T_OWN, G));
        } else {
            compute_kernel_lib::reduce<
                PoolType::SUM,
                ReduceDim::REDUCE_COL,
                cb_red_in,
                cb_red_zero,
                cb_y,
                compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
                compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ReduceFp32Mode::Fast,
                compute_kernel_lib::ReduceAlgorithm::TileSum,
                compute_kernel_lib::ReduceWithinTile::Skip>(compute_kernel_lib::ReduceInputBlockShape::of(G, T_OWN));
        }
    }
}
