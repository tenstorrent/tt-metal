// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// dyn_conv, compute: per tile  out = (E0 + B0) * X + (E1 + B1) * XS  in fp32 dest (SFPU binary ops, exact fp32; E0 / E1
// are unpacked to dest as fp32; B0 / B1 row-broadcast; one RNE to bf16: typecast in the dest before the pack). Order of
// operations = reference_apply: c0 = E0 + b0, t0 = x * c0, c1 = E1 + b1, t1 = c1 * xs, out = t0 + t1. Named
// compile-time args: cb_x, cb_xs, cb_e0, cb_e1, cb_b0, cb_b1, cb_out. Runtime args: 0 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"

using namespace ckernel;

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_xs = get_named_compile_time_arg_val("cb_xs");
    constexpr uint32_t cb_e0 = get_named_compile_time_arg_val("cb_e0");
    constexpr uint32_t cb_e1 = get_named_compile_time_arg_val("cb_e1");
    constexpr uint32_t cb_b0 = get_named_compile_time_arg_val("cb_b0");
    constexpr uint32_t cb_b1 = get_named_compile_time_arg_val("cb_b1");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");

    compute_kernel_hw_startup(cb_x, cb_xs, cb_out);
    CircularBuffer X(cb_x), XS(cb_xs), E0(cb_e0), E1(cb_e1), B0(cb_b0), B1(cb_b1), OUT(cb_out);
    for (uint32_t u = 0; u < units; ++u) {
        X.wait_front(1);
        XS.wait_front(1);
        E0.wait_front(1);
        E1.wait_front(1);
        B0.wait_front(1);
        B1.wait_front(1);
        OUT.reserve_back(1);
        tile_regs_acquire();
        // d0 = x
        reconfig_data_format_srca(cb_x);
        copy_init(cb_x);
        copy_tile(cb_x, 0, 0);
        // d1 = e0 + b0 (c0); d0 = x * c0
        reconfig_data_format_srca(cb_e0);
        copy_init(cb_e0);
        copy_tile(cb_e0, 0, 1);
        reconfig_data_format_srca(cb_b0);
        unary_bcast_init<BroadcastType::ROW>(cb_b0);
        unary_bcast<BroadcastType::ROW>(cb_b0, 0, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        // d1 = e1 + b1 (c1); d3 = xs; d1 = c1 * xs; d0 = d0 + d1
        reconfig_data_format_srca(cb_e1);
        copy_init(cb_e1);
        copy_tile(cb_e1, 0, 1);
        reconfig_data_format_srca(cb_b1);
        unary_bcast_init<BroadcastType::ROW>(cb_b1);
        unary_bcast<BroadcastType::ROW>(cb_b1, 0, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        reconfig_data_format_srca(cb_xs);
        copy_init(cb_xs);
        copy_tile(cb_xs, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(1, 3, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        // RNE to bf16 in the dest (the packer alone truncates)
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
        typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
        OUT.push_back(1);
        X.pop_front(1);
        XS.pop_front(1);
        E0.pop_front(1);
        E1.pop_front(1);
        B0.pop_front(1);
        B1.pop_front(1);
    }
}
