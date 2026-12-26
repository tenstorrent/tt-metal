// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Gated rows, compute: the unit's scalars from the summed statistics (column 0 of cb_gate = c, of cb_norm = c x the
// reciprocal RMS of value x c), then value x c and value x cb_norm x scale.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                   tile_rows = get_named_compile_time_arg_val("tile_rows"),
                   devices = get_named_compile_time_arg_val("devices"),
                   inv_width = get_named_compile_time_arg_val("inv_width"), eps = get_named_compile_time_arg_val("eps"),
                   scale_bits = get_named_compile_time_arg_val("scale"),
                   floor_bits = get_named_compile_time_arg_val("floor");
constexpr uint32_t cb_stats = 0, cb_value = 1, cb_scale = 2, cb_pick = 3, cb_gate = 4, cb_norm = 5, cb_out = 16,
                   cb_normalized = 17;

// DEST d <- 1 / sqrt(d / width + eps)
FORCE_INLINE void reciprocal_rms(uint32_t d) {
    binop_with_scalar_tile_init();
    mul_unary_tile(d, inv_width);
    add_unary_tile(d, eps);
    rsqrt_tile_init();
    rsqrt_tile(d);
}

FORCE_INLINE void multiply(uint32_t a, uint32_t b, uint32_t to) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, to);
}

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    CircularBuffer stats(cb_stats), value(cb_value), scale(cb_scale), pick(cb_pick), gate(cb_gate), norm(cb_norm),
        out(cb_out), normalized(cb_normalized);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_stats, cb_pick, cb_gate);
    pick.wait_front(4);
    for (uint32_t u = first; u < end; ++u) {
        if (u == first || u % tile_rows == 0) {
            if (u != first) {
                scale.pop_front(hidden);
            }
            scale.wait_front(hidden);
        }
        stats.wait_front(devices);
        reconfig_data_format<SrcOrder::Reverse>(cb_stats, cb_pick);
        pack_reconfig_data_format(cb_gate);
        matmul_init(cb_stats, cb_pick);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            for (uint32_t d = 0; d < devices; ++d) {
                matmul_tiles(cb_stats, cb_pick, d, j, j);
            }
        }
        reciprocal_rms(0);
        reciprocal_rms(1);
        multiply(2, 0, 2);
        multiply(2, 1, 2);
        binop_with_scalar_tile_init();
        mul_unary_tile(2, scale_bits);  // the gate g
        copy_dest_values_init();
        copy_dest_values(2, 0);
        abs_tile_init();
        abs_tile(0);
        unary_max_tile_init();
        unary_max_tile(0, floor_bits);
        sqrt_tile_init();
        sqrt_tile(0);
        sign_tile_init();
        sign_tile(2);
        multiply(0, 2, 0);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(0);  // c
        multiply(0, 0, 1);
        multiply(1, 3, 1);
        reciprocal_rms(1);
        multiply(1, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        gate.reserve_back(1);
        norm.reserve_back(1);
        pack_tile(0, cb_gate);
        pack_tile(1, cb_norm);
        tile_regs_release();
        gate.push_back(1);
        norm.push_back(1);
        stats.pop_front(devices);

        gate.wait_front(1);
        norm.wait_front(1);
        value.wait_front(hidden);
        for (uint32_t i = 0; i < hidden; i += 4) {
            reconfig_data_format(cb_value, cb_gate);
            pack_reconfig_data_format(cb_out);
            mul_bcast_cols_init(cb_value, cb_gate);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) {
                mul_tiles_bcast_cols(cb_value, cb_gate, i + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            out.reserve_back(4);
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            out.push_back(4);
            tile_regs_acquire();
            mul_bcast_cols_init(cb_value, cb_norm);
            for (uint32_t j = 0; j < 4; ++j) {
                mul_tiles_bcast_cols(cb_value, cb_norm, i + j, 0, j);
            }
            reconfig_data_format_srca(cb_scale);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_scale);
            for (uint32_t j = 0; j < 4; ++j) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_scale, i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            normalized.reserve_back(4);
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile(j, cb_normalized);
            }
            tile_regs_release();
            normalized.push_back(4);
        }
        gate.pop_front(1);
        norm.pop_front(1);
        value.pop_front(hidden);
    }
}
