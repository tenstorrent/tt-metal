// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front reducer, compute kernel: sums the 64 workers' partial tiles of output tile n (accumulate to dest against a
// zero tile: fp32 sum) -> cb_rs, rounded to bf16 once when packed.  Router tiles are the bf16 logits; the gate tiles go
// through silu and the scalar-gate tile through sigmoid on the fp32 sum (the activations are spread over the reducers
// instead of running one after the other on the gather core).  Named compile-time args: cb_part, cb_zero, cb_rs,
// workers, part_chunk.  Runtime arg 0: activation (0 none, 1 silu, 2 sigmoid).

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    constexpr uint32_t workers = get_named_compile_time_arg_val("workers");
    constexpr uint32_t c_pg = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("part_chunk");
    constexpr uint32_t c_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t c_rs = get_named_compile_time_arg_val("cb_rs");
    const uint32_t act = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(c_pg, c_zero, c_rs);
    DataflowBuffer pg(c_pg);
    DataflowBuffer zero(c_zero);
    DataflowBuffer rs(c_rs);

    zero.wait_front(1);
    DeviceZoneScopedN("dc_sum");
    add_init(c_pg, c_zero, true);
    reconfig_data_format(c_pg, c_zero);
    tile_regs_acquire();
    for (uint32_t k = 0; k < workers; k += chunk) {
        pg.wait_front(k + chunk);
        for (uint32_t d = k; d < k + chunk; ++d) {
            add_tiles(c_pg, c_zero, d, 0, 0);
        }
    }
    if (act == 1) {
        silu_tile_init();
        silu_tile<false>(0);
    } else if (act == 2) {
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false, true>(0);
    }
    tile_regs_commit();
    rs.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(c_rs);
    pack_tile(0, c_rs);
    tile_regs_release();
    rs.push_back(1);
    pg.pop_front(workers);
    zero.pop_front(1);
}
