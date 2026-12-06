// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), reducer core of down output tile `item`: sums the 64 workers' partial tiles (fp32
// accumulate in DST via add_tiles with accumulate-to-dest against a zero tile), then in the same DST tile: silu
// (low-rank tiles -> cb_lr) or, for the injection core, 2 * sigmoid (-> cb_inj, columns 0..3 are the injection
// coefficients). Named compile-time args: devices (= 64 partials), cb_part, cb_zero, cb_lr, cb_inj, gate_r / gate_it
// (QWEN4_HC_GATE_ROWS: silu / sigmoid only on the live rows 0..2 * gate_it - 1, see hr_worker_compute.cpp; the dead
// rows keep the raw sum of the partials: finite, the add_tiles accumulation writes every row).  Runtime args: 0 inject
// (0 / 1).

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t devices = get_named_compile_time_arg_val("devices");
    const uint32_t inject = get_arg_val<uint32_t>(0);
    constexpr uint32_t c_pg = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("part_chunk");
    constexpr uint32_t c_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t c_lr = get_named_compile_time_arg_val("cb_lr");
    constexpr uint32_t c_inj = get_named_compile_time_arg_val("cb_inj");
    constexpr bool gate_r = get_named_compile_time_arg_val("gate_r") != 0;
    constexpr int gate_it = get_named_compile_time_arg_val("gate_it");
    constexpr VectorMode gate_vm = gate_r ? VectorMode::R : VectorMode::RC;

    compute_kernel_hw_startup(c_pg, c_zero, c_lr);
    DataflowBuffer pg(c_pg);
    DataflowBuffer zero(c_zero);
    DataflowBuffer lr(c_lr);
    DataflowBuffer inj(c_inj);

    zero.wait_front(1);
    DeviceZoneScopedN("dc_sum");
    add_init(c_pg, c_zero, true);
    reconfig_data_format(c_pg, c_zero);
    tile_regs_acquire();
    for (uint32_t k = 0; k < devices; k += chunk) {  // sum each chunk of slots as the reader hands it over
        pg.wait_front(k + chunk);
        for (uint32_t d = k; d < k + chunk; ++d) {
            add_tiles(c_pg, c_zero, d, 0, 0);
        }
    }
    if (inject) {
        sigmoid_tile_init<false>();
        sigmoid_tile<gate_vm, false, false, gate_it>(0);
        binop_with_scalar_tile_init();
        mul_unary_tile<true>(0, 0x40000000u);
        tile_regs_commit();
        inj.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(c_inj);
        pack_tile(0, c_inj);
        tile_regs_release();
        inj.push_back(1);
    } else {
        silu_tile_init();
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, false, calculate_silu, (false, gate_it), 0, gate_vm));  // silu_tile<false> with the live-row
                                                                                   // extent
        tile_regs_commit();
        lr.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(c_lr);
        pack_tile(0, c_lr);
        tile_regs_release();
        lr.push_back(1);
    }
    pg.pop_front(devices);
    zero.pop_front(1);
}
