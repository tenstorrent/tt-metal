// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection gate and stream sum (tt/fused/hc_stream_sum.py), compute (fp32 dest), with the chain's rounding
// points (HyperConnection._mix: ttnn.multiply in bf16, the stream adds in fp32, one typecast to bf16):
//   gated_s = bf16(gate_s * xn_s) per stream; x = bf16(gated_0 + gated_1 + ...) summed in fp32, stream 0 first.
// The steps are hc_read's program B steps 2 and 3 (kernels/hc_read/gate_compute.cpp) on one unit at a time.
// Named compile-time args: cb_gate, cb_xn, cb_gated, cb_out, streams, grid_y.
// Common runtime args: 0 units per core, 1 cores with one more (this core's count as in the reader).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
    constexpr uint32_t cb_xn = get_named_compile_time_arg_val("cb_xn");
    constexpr uint32_t cb_gated = get_named_compile_time_arg_val("cb_gated");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    const uint32_t units_base = get_common_arg_val<uint32_t>(0);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(1);
    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t units = units_base + (core_index < units_extra ? 1 : 0);

    compute_kernel_hw_startup(cb_gate, cb_xn, cb_gated);
    for (uint32_t u = 0; u < units; ++u) {
        // gated_s = gate_s * xn_s, rounded to bf16 by the pack.
        cb_wait_front(cb_gate, streams);
        cb_wait_front(cb_xn, streams);
        reconfig_data_format(cb_gate, cb_xn);
        pack_reconfig_data_format(cb_gated);
        mul_tiles_init(cb_gate, cb_xn);
        cb_reserve_back(cb_gated, streams);
        for (uint32_t s = 0; s < streams; ++s) {
            tile_regs_acquire();
            mul_tiles(cb_gate, cb_xn, s, s, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_gated);
            tile_regs_release();
        }
        cb_push_back(cb_gated, streams);
        cb_pop_front(cb_gate, streams);
        cb_pop_front(cb_xn, streams);

        // x = sum of the gated streams in the fp32 dest (stream 0 first), rounded to bf16 once by the pack.
        cb_wait_front(cb_gated, streams);
        reconfig_data_format_srca(cb_gated);
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        copy_tile_init(cb_gated);
        copy_tile(cb_gated, 0, 0);
        for (uint32_t s = 1; s < streams; ++s) {
            copy_tile_init(cb_gated);
            copy_tile(cb_gated, s, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_gated, streams);
    }
}
